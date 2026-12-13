"""Evaluate Round 3 models and val_m9-fitted blends on dev1 and dev2 (zero dev tuning)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import polars as pl
from growth_compare import evaluate, interval
from scipy.optimize import minimize

from recsys.data import CACHE, ROOT

ART = ROOT / "artifacts"
R3 = ART / "round3"
KEYS = ["request_id", "item_id"]
Q = "request_id"


def split_dir(name: str) -> Path:
    return (CACHE if name.startswith("dev") else ART / "train_splits") / name


def load_base_pool(split: str) -> pl.DataFrame:
    d = split_dir(split)
    pos_q = pl.read_parquet(d / "targets.parquet").select(Q).unique()

    def read_pred(path: Path, col: str, alias: str) -> pl.DataFrame:
        return (
            pl.scan_parquet(path)
            .select(KEYS + [col])
            .join(pos_q.lazy(), on=Q, how="semi")
            .rename({col: alias})
            .collect(engine="streaming")
        )

    df = read_pred(ART / f"ltr_preds/setrank_v2/{split}.parquet", "score", "setrank_v2")
    df = df.join(
        read_pred(ART / f"ltr_preds/lgbm_extratrees/{split}.parquet", "score", "et_v1"),
        on=KEYS,
        how="inner",
    )
    df = df.join(
        read_pred(ART / f"ltr_preds/lgbm_binary_v2/{split}.parquet", "score", "bin_v2"),
        on=KEYS,
        how="inner",
    )
    df = df.join(
        pl.scan_parquet(R3 / f"funnel_v2/{split}.parquet")
        .join(pos_q.lazy(), on=Q, how="semi")
        .collect(engine="streaming"),
        on=KEYS,
        how="inner",
    )
    df = df.join(
        pl.scan_parquet(R3 / f"setrank_mt/{split}.parquet")
        .join(pos_q.lazy(), on=Q, how="semi")
        .rename({"score": "setrank_mt", "view_score": "sr_mt_view"})
        .collect(engine="streaming"),
        on=KEYS,
        how="inner",
    )
    # Convert probabilities to log-odds/log space before z-scoring
    df = df.with_columns(
        log_bin_v2=pl.col("bin_v2").clip(1e-7, 1.0 - 1e-7).log(),
        log_funnel_v2=pl.col("funnel_v2").clip(1e-7, 1.0 - 1e-7).log(),
        log_via_view_v2=pl.col("via_view_v2").clip(1e-7, 1.0 - 1e-7).log(),
        log_view_v2=pl.col("view_v2").clip(1e-7, 1.0 - 1e-7).log(),
    )
    return df.sort(KEYS)


def zscore_cols(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return df.with_columns(
        [
            (
                (pl.col(c) - pl.col(c).mean().over(Q))
                / (pl.col(c).std(ddof=0).over(Q) + 1e-6)
            ).alias(f"z_{c}")
            for c in cols
        ]
    )


def fit_listnet_weights(df_val: pl.DataFrame, cols: list[str], l2: float = 50.0) -> np.ndarray:
    """Fit non-negative simplex-like listwise softmax weights strictly on val_m9."""
    tgt = (
        pl.read_parquet(split_dir("val_m9") / "targets.parquet")
        .select(KEYS)
        .unique()
        .with_columns(pl.lit(1.0).alias("y"))
    )
    df_val = df_val.join(tgt, on=KEYS, how="left").with_columns(pl.col("y").fill_null(0.0))
    # Restrict to top-40 by setrank_v2 + positives to focus weights on top-10 ranking
    df_val = df_val.sort([Q, "setrank_v2", "item_id"], descending=[False, True, False]).with_columns(
        pos=pl.col("item_id").cum_count().over(Q)
    )
    top = df_val.filter((pl.col("pos") <= 40) | (pl.col("y") > 0)).sort(KEYS)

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

    bounds = [(0.0, None)] * len(cols)
    res = minimize(obj, np.full(len(cols), 1.0 / len(cols)), jac=True, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        raise RuntimeError(res.message)
    w = np.maximum(res.x, 0.0)
    return w / max(w.sum(), 1e-9)


def main() -> None:
    cols = [
        "setrank_v2",
        "et_v1",
        "setrank_mt",
        "extratrees_v2",
        "multitask_et_v2",
        "log_funnel_v2",
        "log_view_v2",
        "log_bin_v2",
    ]
    print("[r3_evaluate] Loading val_m9 and fitting non-negative listwise weights...", flush=True)
    val_df = zscore_cols(load_base_pool("val_m9"), cols)

    w_all = fit_listnet_weights(val_df, cols, l2=50.0)
    core_cols = ["setrank_v2", "et_v1", "setrank_mt", "multitask_et_v2", "log_funnel_v2"]
    w_core = fit_listnet_weights(val_df, core_cols, l2=50.0)

    print("Weights (all):", dict(zip(cols, np.round(w_all, 4).tolist())), flush=True)
    print("Weights (core):", dict(zip(core_cols, np.round(w_core, 4).tolist())), flush=True)

    report: dict[str, object] = {
        "weights_all": dict(zip(cols, w_all.tolist())),
        "weights_core": dict(zip(core_cols, w_core.tolist())),
    }

    for s in ("dev1", "dev2"):
        df = zscore_cols(load_base_pool(s), cols)
        df = df.with_columns(
            mix_baseline=0.35 * pl.col("z_setrank_v2") + 0.65 * pl.col("z_et_v1"),
            sr_both_et_v1=0.25 * pl.col("z_setrank_v2") + 0.25 * pl.col("z_setrank_mt") + 0.50 * pl.col("z_et_v1"),
            mix_plus_log_funnel=(
                0.30 * pl.col("z_setrank_v2")
                + 0.50 * pl.col("z_et_v1")
                + 0.20 * pl.col("z_log_funnel_v2")
            ),
            mix_plus_mt_all=(
                0.25 * pl.col("z_setrank_v2")
                + 0.40 * pl.col("z_et_v1")
                + 0.15 * pl.col("z_setrank_mt")
                + 0.10 * pl.col("z_multitask_et_v2")
                + 0.10 * pl.col("z_log_funnel_v2")
            ),
            val_fit_core=sum(float(w) * pl.col(f"z_{c}") for w, c in zip(w_core, core_cols)),
            val_fit_all=sum(float(w) * pl.col(f"z_{c}") for w, c in zip(w_all, cols)),
        )

        ref_sr = evaluate(df, s, "setrank_v2")
        ref_mix = evaluate(df, s, "mix_baseline")
        res = {}
        for m in [
            "setrank_v2",
            "et_v1",
            "mix_baseline",
            "setrank_mt",
            "log_funnel_v2",
            "sr_both_et_v1",
            "mix_plus_log_funnel",
            "mix_plus_mt_all",
            "val_fit_core",
            "val_fit_all",
        ]:
            perf = evaluate(df, s, m)
            d_sr = (perf["ndcg"] - ref_sr["ndcg"]).to_numpy()
            d_mix = (perf["ndcg"] - ref_mix["ndcg"]).to_numpy()
            res[m] = {
                "ndcg": float(perf["ndcg"].mean()),
                "r100": float(perf["r100"].mean()),
                "hits10": int(perf["hits"].sum()),
                "delta_vs_sr": float(d_sr.mean()),
                "ci_vs_sr": interval(d_sr, perf["user_id"].to_numpy()),
                "delta_vs_mix": float(d_mix.mean()),
                "ci_vs_mix": interval(d_mix, perf["user_id"].to_numpy()),
            }
            print(
                f"{s} {m:20s} ndcg={res[m]['ndcg']:.5f} r100={res[m]['r100']:.5f} "
                f"hits10={res[m]['hits10']} d_sr={res[m]['delta_vs_sr']:+.5f} "
                f"d_mix={res[m]['delta_vs_mix']:+.5f}",
                flush=True,
            )
        report[s] = res

    (R3 / "metrics.json").write_text(json.dumps(report, indent=2))
    print("[r3_evaluate] Saved artifacts/round3/metrics.json", flush=True)


if __name__ == "__main__":
    main()
