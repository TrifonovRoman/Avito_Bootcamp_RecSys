"""Score official expanded 130-feature pool with Fresh 7-Day Funnel Trio and validate CSV."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from catboost import CatBoostClassifier
from submit_setrank import validate

from recsys.data import ROOT, raw

ART = ROOT / "artifacts"
R4 = ART / "round4"
R5 = ART / "round5"
POOL_PARTS = R4 / "official/pool_parts"
KEYS = ["request_id", "item_id"]
Q, I = KEYS


def adjust_prior(prob: np.ndarray, neg_factor: float) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p)) - math.log(neg_factor)
    return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)


class FreshTrioScorer:
    def __init__(self) -> None:
        meta = json.loads((R5 / "fresh_trio/metrics.json").read_text())
        self.neg_view_factor = float(meta["neg_view_factor"])
        self.neg_nv_factor = float(meta["neg_nv_factor"])
        d = R5 / "fresh_trio"

        self.lgb_v = lgb.Booster(model_file=str(d / "lgb_view.txt"))
        self.lgb_cv = lgb.Booster(model_file=str(d / "lgb_cv.txt"))
        self.lgb_cnv = lgb.Booster(model_file=str(d / "lgb_cnv.txt"))

        self.xgb_v = xgb.XGBClassifier()
        self.xgb_v.load_model(str(d / "xgb_view.ubj"))
        self.xgb_cv = xgb.XGBClassifier()
        self.xgb_cv.load_model(str(d / "xgb_cv.ubj"))
        self.xgb_cnv = xgb.XGBClassifier()
        self.xgb_cnv.load_model(str(d / "xgb_cnv.ubj"))

        self.cb_v = CatBoostClassifier()
        self.cb_v.load_model(str(d / "cb_view.cbm"))
        self.cb_cv = CatBoostClassifier()
        self.cb_cv.load_model(str(d / "cb_cv.cbm"))
        self.cb_cnv = CatBoostClassifier()
        self.cb_cnv.load_model(str(d / "cb_cnv.cbm"))

    def score_matrix(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lpv = adjust_prior(self.lgb_v.predict(X, num_threads=6), self.neg_view_factor)
        lpcv = np.clip(self.lgb_cv.predict(X, num_threads=6).astype(np.float32), 1e-7, 1.0 - 1e-7)
        lpcnv = adjust_prior(self.lgb_cnv.predict(X, num_threads=6), self.neg_nv_factor)
        lf = np.clip(lpv * lpcv + (1.0 - lpv) * lpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        xpv = adjust_prior(self.xgb_v.predict_proba(X)[:, 1], self.neg_view_factor)
        xpcv = np.clip(self.xgb_cv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        xpcnv = adjust_prior(self.xgb_cnv.predict_proba(X)[:, 1], self.neg_nv_factor)
        xf = np.clip(xpv * xpcv + (1.0 - xpv) * xpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        cpv = adjust_prior(self.cb_v.predict_proba(X)[:, 1], self.neg_view_factor)
        cpcv = np.clip(self.cb_cv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        cpcnv = adjust_prior(self.cb_cnv.predict_proba(X)[:, 1], self.neg_nv_factor)
        cf = np.clip(cpv * cpcv + (1.0 - cpv) * cpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        trio_log = ((np.log(lf) + np.log(xf) + np.log(cf)) / 3.0).astype(np.float32)
        return trio_log, lf, xf, cf


def verify_dev2(scorer: FreshTrioScorer, feature_cols: list[str]) -> None:
    dev2 = pl.read_parquet(R4 / "pool_cache/dev2.parquet").sort(KEYS)
    X = dev2.select(feature_cols).to_numpy().astype(np.float32)
    trio_log, lf, xf, cf = scorer.score_matrix(X)
    ref = pl.read_parquet(R5 / "fresh_trio/dev2.parquet").sort(KEYS)
    assert np.allclose(lf, ref["r5_lgb_f"].to_numpy(), atol=1e-6), "LGB mismatch"
    assert np.allclose(xf, ref["r5_xgb_f"].to_numpy(), atol=1e-6), "XGB mismatch"
    assert np.allclose(cf, ref["r5_cb_f"].to_numpy(), atol=1e-6), "CB mismatch"
    assert np.allclose(trio_log, ref["r5_trio_log"].to_numpy(), atol=1e-5), "Trio mismatch"
    print(f"[r5_submit] Exact dev2 replay verified on {len(trio_log)} rows!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--r4-weight", type=float, default=0.0, help="Blend weight on Submit #3 r4_funnel_trio_log")
    p.add_argument("--out-name", default="04_r5_fresh_funnel_trio")
    args = p.parse_args()

    t0 = time.perf_counter()
    feature_cols = [
        c
        for c in pl.scan_parquet(R4 / "pool_cache/dev2.parquet").collect_schema().names()
        if c not in (Q, I, "label", "viewed")
    ]
    assert len(feature_cols) == 130

    cache_scores = R5 / "official_fresh_trio_scores.parquet"
    if cache_scores.exists():
        print(f"[r5_submit] Loading cached {cache_scores}...", flush=True)
        all_scores = pl.read_parquet(cache_scores)
    else:
        scorer = FreshTrioScorer()
        verify_dev2(scorer, feature_cols)
        parts = sorted(POOL_PARTS.glob("part_*.parquet"))
        assert len(parts) == 4
        score_dfs = []
        for part in parts:
            t_p = time.perf_counter()
            df = pl.read_parquet(part)
            X = df.select(feature_cols).to_numpy().astype(np.float32)
            trio_log, lf, xf, cf = scorer.score_matrix(X)
            if not np.isfinite(trio_log).all():
                raise ValueError(f"Non-finite scores in {part.name}")
            score_dfs.append(
                df.select(KEYS).with_columns(
                    r5_score=pl.Series(trio_log, dtype=pl.Float32),
                    lgb_f=pl.Series(lf, dtype=pl.Float32),
                    xgb_f=pl.Series(xf, dtype=pl.Float32),
                    cb_f=pl.Series(cf, dtype=pl.Float32),
                )
            )
            print(f"[r5_submit] scored {part.name}: rows={df.height} in {time.perf_counter() - t_p:.1f}s", flush=True)
            del df, X
            gc.collect()
        all_scores = pl.concat(score_dfs)
        all_scores.write_parquet(cache_scores)

    if args.r4_weight > 0.0:
        w4 = float(args.r4_weight)
        r4_sc = pl.read_parquet(R4 / "official/r4_funnel_trio_scores.parquet", columns=KEYS + ["score"]).rename(
            {"score": "r4_score"}
        )
        scored = all_scores.select(KEYS + ["r5_score"]).join(r4_sc, on=KEYS, validate="1:1").with_columns(
            final_score=(1.0 - w4) * pl.col("r5_score") + w4 * pl.col("r4_score")
        )
        print(f"[r5_submit] Blended {(1 - w4):.2f} * r5_fresh + {w4:.2f} * r4_trio", flush=True)
    else:
        scored = all_scores.select(KEYS + [pl.col("r5_score").alias("final_score")])

    base_keys = pl.read_parquet(ART / "ltr_cache/official.parquet", columns=KEYS).with_columns(
        in_base=pl.lit(True)
    )
    top10_pairs = (
        scored.sort([Q, "final_score", I], descending=[False, True, False])
        .group_by(Q)
        .head(10)
        .join(base_keys, on=KEYS, how="left")
    )
    n_ex = int(top10_pairs["in_base"].null_count())
    n_req_ex = int(top10_pairs.filter(pl.col("in_base").is_null())[Q].n_unique())
    print(
        f"[r5_submit] top10_extra_slots={n_ex}/{top10_pairs.height} ({100 * n_ex / top10_pairs.height:.2f}%) "
        f"across {n_req_ex} requests",
        flush=True,
    )

    top = (
        scored.sort([Q, "final_score", I], descending=[False, True, False])
        .group_by(Q)
        .agg(pl.col(I).head(10).cast(pl.String).str.join(" ").alias("item_ids"))
    )
    out = ROOT / f"submissions/{args.out_name}/answer.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    (
        pl.read_parquet(raw("requests"))
        .select(Q)
        .join(top, on=Q, how="left", validate="1:1", maintain_order="left")
        .write_csv(tmp)
    )
    validate(tmp)
    tmp.replace(out)
    print(f"[r5_submit] Validated & saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
