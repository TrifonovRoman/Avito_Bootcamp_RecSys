"""Score the official expanded 130-feature pool with Round 4 Funnel Trio and generate validated Stepik CSV."""

from __future__ import annotations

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
OFF_DIR = R4 / "official"
POOL_PARTS = OFF_DIR / "pool_parts"
KEYS = ["request_id", "item_id"]
Q, I = KEYS


def adjust_prior(prob: np.ndarray, neg_factor: float) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p)) - math.log(neg_factor)
    return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)


class FunnelTrioScorer:
    """Exact replayable scorer for r4_funnel_trio_log (1/3 LGB + 1/3 XGB + 1/3 CB Funnel)."""

    def __init__(self) -> None:
        gbdt_meta = json.loads((R4 / "gbdt/metrics.json").read_text())
        self.neg_view_factor = float(gbdt_meta["neg_view_factor"])
        self.neg_nv_factor = float(gbdt_meta["neg_nv_factor"])

        # LightGBM Funnel
        self.lgb_v = lgb.Booster(model_file=str(R4 / "gbdt/r4_view.txt"))
        self.lgb_cv = lgb.Booster(model_file=str(R4 / "gbdt/r4_contact_given_view.txt"))
        self.lgb_cnv = lgb.Booster(model_file=str(R4 / "gbdt/r4_contact_given_noview.txt"))

        # XGBoost Funnel
        self.xgb_v = xgb.XGBClassifier()
        self.xgb_v.load_model(str(R4 / "funnels_multi/xgb_view.ubj"))
        self.xgb_cv = xgb.XGBClassifier()
        self.xgb_cv.load_model(str(R4 / "funnels_multi/xgb_cv.ubj"))
        self.xgb_cnv = xgb.XGBClassifier()
        self.xgb_cnv.load_model(str(R4 / "funnels_multi/xgb_cnv.ubj"))

        # CatBoost Funnel
        self.cb_v = CatBoostClassifier()
        self.cb_v.load_model(str(R4 / "funnels_multi/cb_view.cbm"))
        self.cb_cv = CatBoostClassifier()
        self.cb_cv.load_model(str(R4 / "funnels_multi/cb_cv.cbm"))
        self.cb_cnv = CatBoostClassifier()
        self.cb_cnv.load_model(str(R4 / "funnels_multi/cb_cnv.cbm"))

    def score_matrix(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # 1. LightGBM Funnel
        lpv = adjust_prior(self.lgb_v.predict(X, num_threads=6), self.neg_view_factor)
        lpcv = np.clip(self.lgb_cv.predict(X, num_threads=6).astype(np.float32), 1e-7, 1.0 - 1e-7)
        lpcnv = adjust_prior(self.lgb_cnv.predict(X, num_threads=6), self.neg_nv_factor)
        lf = np.clip(lpv * lpcv + (1.0 - lpv) * lpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        # 2. XGBoost Funnel
        xpv = adjust_prior(self.xgb_v.predict_proba(X)[:, 1], self.neg_view_factor)
        xpcv = np.clip(self.xgb_cv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        xpcnv = adjust_prior(self.xgb_cnv.predict_proba(X)[:, 1], self.neg_nv_factor)
        xf = np.clip(xpv * xpcv + (1.0 - xpv) * xpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        # 3. CatBoost Funnel
        cpv = adjust_prior(self.cb_v.predict_proba(X)[:, 1], self.neg_view_factor)
        cpcv = np.clip(self.cb_cv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        cpcnv = adjust_prior(self.cb_cnv.predict_proba(X)[:, 1], self.neg_nv_factor)
        cf = np.clip(cpv * cpcv + (1.0 - cpv) * cpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        trio_log = ((np.log(lf) + np.log(xf) + np.log(cf)) / 3.0).astype(np.float32)
        return trio_log, lf, xf, cf


def verify_dev2_replay(scorer: FunnelTrioScorer, feature_cols: list[str]) -> None:
    """Confirm exact numerical parity against saved dev2 Round 4 predictions."""
    dev2 = pl.read_parquet(R4 / "pool_cache/dev2.parquet").sort(KEYS)
    X = dev2.select(feature_cols).to_numpy().astype(np.float32)
    trio_log, lf, xf, cf = scorer.score_matrix(X)

    ref_gb = pl.read_parquet(R4 / "gbdt/dev2.parquet").sort(KEYS)
    ref_fm = pl.read_parquet(R4 / "funnels_multi/dev2.parquet").sort(KEYS)
    assert np.allclose(lf, ref_gb["r4_funnel"].to_numpy(), atol=1e-6), "LGB replay mismatch"
    assert np.allclose(xf, ref_fm["r4_xgb_funnel"].to_numpy(), atol=2e-4, rtol=2e-3), "XGB replay mismatch"
    assert np.allclose(cf, ref_fm["r4_cb_funnel"].to_numpy(), atol=2e-4, rtol=2e-3), "CB replay mismatch"
    assert np.corrcoef(xf, ref_fm["r4_xgb_funnel"].to_numpy())[0, 1] > 0.999999
    assert np.corrcoef(cf, ref_fm["r4_cb_funnel"].to_numpy())[0, 1] > 0.999999
    assert np.isfinite(trio_log).all(), "Non-finite replay scores"
    print(f"[r4_submit] dev2 exact replay verified on {len(trio_log)} rows!", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    feature_cols = [
        c
        for c in pl.scan_parquet(R4 / "pool_cache/dev2.parquet").collect_schema().names()
        if c not in (Q, I, "label", "viewed")
    ]
    assert len(feature_cols) == 130

    scorer = FunnelTrioScorer()
    verify_dev2_replay(scorer, feature_cols)

    parts = sorted(POOL_PARTS.glob("part_*.parquet"))
    assert len(parts) == 4, f"Expected 4 pool parts, found {len(parts)}"

    top_dfs = []
    score_dfs = []
    total_rows = 0
    for p in parts:
        t_p = time.perf_counter()
        df = pl.read_parquet(p)
        total_rows += df.height
        X = df.select(feature_cols).to_numpy().astype(np.float32)
        trio_log, lf, xf, cf = scorer.score_matrix(X)
        if not np.isfinite(trio_log).all():
            raise ValueError(f"Non-finite scores in {p.name}")

        scored = df.select(KEYS).with_columns(
            score=pl.Series(trio_log, dtype=pl.Float32),
            lgb_f=pl.Series(lf, dtype=pl.Float32),
            xgb_f=pl.Series(xf, dtype=pl.Float32),
            cb_f=pl.Series(cf, dtype=pl.Float32),
        )
        score_dfs.append(scored)
        top_part = (
            scored.sort([Q, "score", I], descending=[False, True, False])
            .group_by(Q)
            .agg(pl.col(I).head(10).cast(pl.String).str.join(" ").alias("item_ids"))
        )
        top_dfs.append(top_part)
        print(
            f"[r4_submit] scored {p.name}: rows={df.height} in {time.perf_counter() - t_p:.1f}s",
            flush=True,
        )
        del df, X, scored
        gc.collect()

    all_scores = pl.concat(score_dfs)
    all_scores.write_parquet(OFF_DIR / "r4_funnel_trio_scores.parquet")

    # Diagnostics: how many top-10 items came from extra Two-Tower / Session pool
    base_keys = pl.read_parquet(ART / "ltr_cache/official.parquet", columns=KEYS).with_columns(
        in_base=pl.lit(True)
    )
    top10_pairs = (
        all_scores.sort([Q, "score", I], descending=[False, True, False])
        .group_by(Q)
        .head(10)
        .join(base_keys, on=KEYS, how="left")
    )
    n_extra_slots = int(top10_pairs["in_base"].null_count())
    n_reqs_with_extra = int(top10_pairs.filter(pl.col("in_base").is_null())[Q].n_unique())
    print(
        f"[r4_submit] Total candidates={total_rows}, top10_extra_slots={n_extra_slots}/{top10_pairs.height} "
        f"({100 * n_extra_slots / top10_pairs.height:.2f}%) across {n_reqs_with_extra} requests",
        flush=True,
    )

    top = pl.concat(top_dfs)
    out = ROOT / "submissions/03_r4_funnel_trio/answer.csv"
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
    print(f"[r4_submit] Validated & saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
