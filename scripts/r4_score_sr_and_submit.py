"""Score official expanded pool with r4_setrank (PyTorch process) and build validated grand_70_30 CSV."""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
import torch
from r4_train_setrank import ExpandedSetRank, pack_eval_queries, predict_eval
from submit_setrank import validate

from recsys.data import ROOT, raw
from recsys.ltr.neural_rerank import transform_features

torch.set_num_threads(6)

ART = ROOT / "artifacts"
R4 = ART / "round4"
POOL_PARTS = R4 / "official/pool_parts"
KEYS = ["request_id", "item_id"]
Q, I = KEYS


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over(Q)) / (
        pl.col(col).std(ddof=0).over(Q) + 1e-6
    )


def main() -> None:
    t0 = time.perf_counter()
    sr_out = R4 / "official/r4_sr_scores.parquet"

    if sr_out.exists():
        print(f"[r4_grand_off] Loading cached {sr_out}...", flush=True)
        sr_df = pl.read_parquet(sr_out)
    else:
        sc = np.load(R4 / "setrank/scaler.npz")
        mean, std = sc["mean"], sc["std"]
        feature_cols = sc["feature_cols"].tolist()

        model = ExpandedSetRank(len(feature_cols), d_model=128, nhead=4, dropout=0.18).eval()
        model.load_state_dict(torch.load(R4 / "setrank/model.pt", map_location="cpu", weights_only=True))

        # Exact dev2 replay check
        dev2 = pl.read_parquet(R4 / "pool_cache/dev2.parquet").sort(KEYS)
        X2 = transform_features(dev2.select(feature_cols).to_numpy().astype(np.float32), mean, std)
        qs2 = pack_eval_queries(dev2[Q].to_numpy(), X2)
        pc2, _ = predict_eval(model, qs2, dev2.height, batch_size=128)
        ref2 = pl.read_parquet(R4 / "setrank/dev2.parquet").sort(KEYS)["r4_setrank"].to_numpy()
        assert np.allclose(pc2, ref2, atol=1e-5), f"r4_setrank replay mismatch: max={np.abs(pc2 - ref2).max()}"
        print(f"[r4_grand_off] dev2 SetRank exact replay verified on {len(pc2)} rows!", flush=True)
        del dev2, X2, qs2, pc2, ref2
        gc.collect()

        dfs = []
        for part in sorted(POOL_PARTS.glob("part_*.parquet")):
            t_p = time.perf_counter()
            df = pl.read_parquet(part)
            X = transform_features(df.select(feature_cols).to_numpy().astype(np.float32), mean, std)
            qs = pack_eval_queries(df[Q].to_numpy(), X)
            pc, _ = predict_eval(model, qs, df.height, batch_size=128)
            if not np.isfinite(pc).all():
                raise ValueError(f"Non-finite SetRank scores in {part.name}")
            dfs.append(df.select(KEYS).with_columns(r4_setrank=pl.Series(pc, dtype=pl.Float32)))
            print(f"[r4_grand_off] scored {part.name} ({df.height} rows) in {time.perf_counter() - t_p:.1f}s", flush=True)
            del df, X, qs, pc
            gc.collect()
        sr_df = pl.concat(dfs)
        sr_df.write_parquet(sr_out)

    # Combine grand_70_30 = 0.70 * z(trio_log.clip(-11)) + 0.18 * z(r4_multitask_et) + 0.12 * z(r4_setrank)
    trio_df = pl.read_parquet(R4 / "official/r4_funnel_trio_scores.parquet", columns=KEYS + ["score"]).rename(
        {"score": "trio_log"}
    )
    mt_df = pl.read_parquet(R4 / "official/r4_mt_scores.parquet")

    both = (
        trio_df.join(mt_df, on=KEYS, validate="1:1")
        .join(sr_df, on=KEYS, validate="1:1")
        .with_columns(trio_c=pl.col("trio_log").clip(lower_bound=-11.0))
        .with_columns(
            grand_70_30=(
                0.70 * z("trio_c")
                + 0.18 * z("r4_multitask_et")
                + 0.12 * z("r4_setrank")
            ).cast(pl.Float32)
        )
    )
    if not both["grand_70_30"].is_finite().all():
        raise ValueError("Non-finite grand_70_30 scores")

    base_keys = pl.read_parquet(ART / "ltr_cache/official.parquet", columns=KEYS).with_columns(
        in_base=pl.lit(True)
    )
    top10 = (
        both.sort([Q, "grand_70_30", I], descending=[False, True, False])
        .group_by(Q)
        .head(10)
        .join(base_keys, on=KEYS, how="left")
    )
    n_ex = int(top10["in_base"].null_count())
    n_req_ex = int(top10.filter(pl.col("in_base").is_null())[Q].n_unique())
    print(
        f"[r4_grand_off] top10_extra_slots={n_ex}/{top10.height} ({100 * n_ex / top10.height:.2f}%) "
        f"across {n_req_ex} requests",
        flush=True,
    )

    top = (
        both.sort([Q, "grand_70_30", I], descending=[False, True, False])
        .group_by(Q)
        .agg(pl.col(I).head(10).cast(pl.String).str.join(" ").alias("item_ids"))
    )
    out = ROOT / "submissions/04_r4_grand_70_30/answer.csv"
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
    print(f"[r4_grand_off] Validated & saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
