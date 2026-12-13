"""Unified Round 4 evaluation: Multi-Family Funnels + Multi-Task GBDT + SetRank vs Base Mix."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
from growth_compare import evaluate, interval
from scipy.optimize import minimize

from recsys.data import CACHE, ROOT

ART = ROOT / "artifacts"
R4 = ART / "round4"
KEYS = ["request_id", "item_id"]
Q, I = KEYS


def split_dir(name: str) -> Path:
    return (CACHE if name.startswith("dev") else ART / "train_splits") / name


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over(Q)) / (
        pl.col(col).std(ddof=0).over(Q) + 1e-6
    )


def load_split(s: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    gb = pl.read_parquet(R4 / f"gbdt/{s}.parquet")
    sr = pl.read_parquet(R4 / f"setrank/{s}.parquet")
    fm = pl.read_parquet(R4 / f"funnels_multi/{s}.parquet")
    df = gb.join(sr, on=KEYS, how="inner").join(fm, on=KEYS, how="inner")

    base_sr = (
        pl.read_parquet(ART / f"ltr_preds/setrank_v2/{s}.parquet", columns=KEYS + ["score"])
        .join(df.select(Q).unique(), on=Q, how="semi")
        .rename({"score": "setrank_v2"})
    )
    base_et = (
        pl.read_parquet(ART / f"ltr_preds/lgbm_extratrees/{s}.parquet", columns=KEYS + ["score"])
        .join(df.select(Q).unique(), on=Q, how="semi")
        .rename({"score": "et_v1"})
    )
    base = base_sr.join(base_et, on=KEYS, how="inner").with_columns(
        mix=0.35 * z("setrank_v2") + 0.65 * z("et_v1"),
        in_base=pl.lit(True),
    )

    df = df.join(base, on=KEYS, how="left").with_columns(
        log_lgb_funnel=pl.col("r4_funnel").clip(1e-7, 1.0 - 1e-7).log(),
        log_xgb_funnel=pl.col("r4_xgb_funnel").clip(1e-7, 1.0 - 1e-7).log(),
        log_cb_funnel=pl.col("r4_cb_funnel").clip(1e-7, 1.0 - 1e-7).log(),
    )
    return df, base


def fit_val_weights(df_val: pl.DataFrame, cols: list[str], l2: float = 80.0) -> np.ndarray:
    """Fit non-negative listwise softmax weights strictly on val_m9 (zero dev tuning)."""
    tgt = (
        pl.read_parquet(split_dir("val_m9") / "targets.parquet")
        .select(KEYS)
        .unique()
        .with_columns(pl.lit(1.0).alias("y"))
    )
    d = df_val.with_columns([z(c).alias(f"z_{c}") for c in cols])
    d = d.join(tgt, on=KEYS, how="left").with_columns(pl.col("y").fill_null(0.0))
    d = d.sort([Q, "log_lgb_funnel", I], descending=[False, True, False]).with_columns(
        pos=pl.col(I).cum_count().over(Q)
    )
    top = d.filter((pl.col("pos") <= 50) | (pl.col("y") > 0)).sort(KEYS)
    X = top.select([f"z_{c}" for c in cols]).to_numpy().astype(np.float64)
    y = top["y"].to_numpy().astype(np.float64)
    sizes = top[Q].rle().struct.field("len").to_numpy().astype(np.int64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        s = X @ w
        s -= np.repeat(np.maximum.reduceat(s, starts), sizes)
        exp = np.exp(s)
        sums = np.add.reduceat(exp, starts)
        mass = np.add.reduceat(y, starts)
        loss = float(mass @ np.log(sums) - y @ s + 0.5 * l2 * (w @ w))
        grad = X.T @ (exp * np.repeat(mass / sums, sizes) - y) + l2 * w
        return loss, grad

    res = minimize(
        obj,
        np.full(len(cols), 1.0 / len(cols)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(cols),
    )
    if not res.success:
        raise RuntimeError(res.message)
    w = np.maximum(res.x, 0.0)
    return w / max(w.sum(), 1e-9)


def add_blends(df: pl.DataFrame, fit_cols: list[str], w_fit: np.ndarray) -> pl.DataFrame:
    df = df.with_columns(
        # 1. Pure calibrated probability averages of the 3 Funnel families (zero tuned weights!)
        r4_funnel_trio_prob=(
            (pl.col("r4_funnel") + pl.col("r4_xgb_funnel") + pl.col("r4_cb_funnel")) / 3.0
        ),
        r4_funnel_trio_log=(
            (pl.col("log_lgb_funnel") + pl.col("log_xgb_funnel") + pl.col("log_cb_funnel")) / 3.0
        ),
        # 2. Expanded-pool multi-family ensembles (Funnels + MultiTask ET + SetRank)
        r4_funnel_plus_mt=(
            0.25 * z("log_lgb_funnel")
            + 0.25 * z("log_xgb_funnel")
            + 0.25 * z("log_cb_funnel")
            + 0.25 * z("r4_multitask_et")
        ),
        r4_grand_v2=(
            0.22 * z("log_lgb_funnel")
            + 0.22 * z("log_xgb_funnel")
            + 0.22 * z("log_cb_funnel")
            + 0.19 * z("r4_multitask_et")
            + 0.15 * z("r4_setrank")
        ),
        r4_val_fit=sum(float(w) * z(c) for w, c in zip(w_fit, fit_cols)),
    )

    # 3. Clean scale-aligned hybrid of Expanded Grand v2 + Base Mix (no artificial jump!)
    df = df.with_columns(
        _base_r4_mean=pl.col("r4_grand_v2").filter(pl.col("in_base").is_not_null()).mean().over(Q),
        _base_r4_std=pl.col("r4_grand_v2").filter(pl.col("in_base").is_not_null()).std(ddof=0).over(Q) + 1e-6,
        _base_mix_mean=pl.col("mix").mean().over(Q),
        _base_mix_std=pl.col("mix").std(ddof=0).over(Q) + 1e-6,
        _base_ft_mean=pl.col("r4_funnel_trio_log").filter(pl.col("in_base").is_not_null()).mean().over(Q),
        _base_ft_std=pl.col("r4_funnel_trio_log").filter(pl.col("in_base").is_not_null()).std(ddof=0).over(Q) + 1e-6,
    ).with_columns(
        _aligned_mix_g=(
            ((pl.col("mix") - pl.col("_base_mix_mean")) / pl.col("_base_mix_std"))
            * pl.col("_base_r4_std")
            + pl.col("_base_r4_mean")
        ),
        _aligned_mix_ft=(
            ((pl.col("mix") - pl.col("_base_mix_mean")) / pl.col("_base_mix_std"))
            * pl.col("_base_ft_std")
            + pl.col("_base_ft_mean")
        ),
    ).with_columns(
        r4_hybrid_grand_30=pl.when(pl.col("in_base").is_not_null())
        .then(0.30 * pl.col("_aligned_mix_g") + 0.70 * pl.col("r4_grand_v2"))
        .otherwise(pl.col("r4_grand_v2")),
        r4_hybrid_funnel_35=pl.when(pl.col("in_base").is_not_null())
        .then(0.35 * pl.col("_aligned_mix_ft") + 0.65 * pl.col("r4_funnel_trio_log"))
        .otherwise(pl.col("r4_funnel_trio_log")),
    )
    return df


def main() -> None:
    fit_cols = [
        "log_lgb_funnel",
        "log_xgb_funnel",
        "log_cb_funnel",
        "r4_multitask_et",
        "r4_extratrees",
        "r4_setrank",
    ]
    val_df, _ = load_split("val_m9")
    w_fit = fit_val_weights(val_df, fit_cols, l2=80.0)
    print("val_m9 fitted weights:", dict(zip(fit_cols, np.round(w_fit, 4).tolist())), flush=True)
    del val_df

    models = [
        "r4_extratrees",
        "r4_multitask_et",
        "r4_setrank",
        "log_lgb_funnel",
        "log_xgb_funnel",
        "log_cb_funnel",
        "r4_funnel_trio_prob",
        "r4_funnel_trio_log",
        "r4_funnel_plus_mt",
        "r4_grand_v2",
        "r4_val_fit",
        "r4_hybrid_grand_30",
        "r4_hybrid_funnel_35",
    ]
    report: dict[str, object] = {
        "val_fit_weights": dict(zip(fit_cols, w_fit.tolist())),
    }
    for s in ("val_m9", "dev1", "dev2"):
        df, base = load_split(s)
        df = add_blends(df, fit_cols, w_fit)
        targets = pl.read_parquet(split_dir(s) / "targets.parquet").select(KEYS).unique()

        ref_sr = evaluate(base, s, "setrank_v2")
        ref_mix = evaluate(base, s, "mix")
        res: dict[str, dict] = {
            "setrank_v2": {
                "ndcg": float(ref_sr["ndcg"].mean()),
                "r100": float(ref_sr["r100"].mean()),
                "hits10": int(ref_sr["hits"].sum()),
                "extra_hits10": 0,
                "extra_slots10": 0,
            },
            "mix_baseline": {
                "ndcg": float(ref_mix["ndcg"].mean()),
                "r100": float(ref_mix["r100"].mean()),
                "hits10": int(ref_mix["hits"].sum()),
                "extra_hits10": 0,
                "extra_slots10": 0,
            },
        }
        print(
            f"\n=== {s} === base setrank_v2={res['setrank_v2']['ndcg']:.5f} "
            f"mix_baseline={res['mix_baseline']['ndcg']:.5f}",
            flush=True,
        )
        for m in models:
            perf = evaluate(df, s, m)
            top10 = df.sort([Q, m, I], descending=[False, True, False]).group_by(Q).head(10)
            hits = top10.join(targets, on=KEYS, how="semi")
            d_sr = (perf["ndcg"] - ref_sr["ndcg"]).to_numpy()
            d_mix = (perf["ndcg"] - ref_mix["ndcg"]).to_numpy()
            res[m] = {
                "ndcg": float(perf["ndcg"].mean()),
                "r100": float(perf["r100"].mean()),
                "pool": float(perf["pool"].mean()),
                "hits10": len(hits),
                "extra_hits10": int(hits["in_base"].null_count()),
                "extra_slots10": int(top10["in_base"].null_count()),
                "delta_vs_sr": float(d_sr.mean()),
                "ci_vs_sr": interval(d_sr, perf["user_id"].to_numpy()),
                "delta_vs_mix": float(d_mix.mean()),
                "ci_vs_mix": interval(d_mix, perf["user_id"].to_numpy()),
            }
            ci_sr = res[m]["ci_vs_sr"]
            print(
                f"{s:6s} {m:20s} ndcg={res[m]['ndcg']:.5f} r100={res[m]['r100']:.5f} "
                f"hits10={res[m]['hits10']:4d} (ex={res[m]['extra_hits10']:3d}/{res[m]['extra_slots10']:4d}) "
                f"d_sr={res[m]['delta_vs_sr']:+.5f} [{ci_sr[0]:+.5f},{ci_sr[1]:+.5f}] "
                f"d_mix={res[m]['delta_vs_mix']:+.5f}",
                flush=True,
            )
        report[s] = res

    (R4 / "metrics.json").write_text(json.dumps(report, indent=2))
    print("\n[r4_compare] Saved artifacts/round4/metrics.json", flush=True)


if __name__ == "__main__":
    main()
