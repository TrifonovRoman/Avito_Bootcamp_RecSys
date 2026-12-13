"""Score official expanded 130-feature pool with r4_multitask_et (LightGBM process)."""

from __future__ import annotations

import gc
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

from recsys.data import ROOT

ART = ROOT / "artifacts"
R4 = ART / "round4"
POOL_PARTS = R4 / "official/pool_parts"
KEYS = ["request_id", "item_id"]
Q, I = KEYS


def main() -> None:
    t0 = time.perf_counter()
    out_path = R4 / "official/r4_mt_scores.parquet"
    if out_path.exists():
        print(f"[r4_mt_off] {out_path} already exists, skipping.", flush=True)
        return

    feature_cols = [
        c
        for c in pl.scan_parquet(R4 / "pool_cache/dev2.parquet").collect_schema().names()
        if c not in (Q, I, "label", "viewed")
    ]
    booster = lgb.Booster(model_file=str(R4 / "gbdt/r4_multitask_et.txt"))

    # Exact dev2 replay check
    dev2 = pl.read_parquet(R4 / "pool_cache/dev2.parquet").sort(KEYS)
    p2 = booster.predict(dev2.select(feature_cols).to_numpy().astype(np.float32), num_threads=6).astype(np.float32)
    ref2 = pl.read_parquet(R4 / "gbdt/dev2.parquet").sort(KEYS)["r4_multitask_et"].to_numpy()
    assert np.allclose(p2, ref2, atol=1e-6), "r4_multitask_et replay mismatch"
    print(f"[r4_mt_off] dev2 exact replay verified on {len(p2)} rows!", flush=True)
    del dev2, p2, ref2
    gc.collect()

    dfs = []
    for part in sorted(POOL_PARTS.glob("part_*.parquet")):
        df = pl.read_parquet(part)
        sc = booster.predict(df.select(feature_cols).to_numpy().astype(np.float32), num_threads=6).astype(np.float32)
        if not np.isfinite(sc).all():
            raise ValueError(f"Non-finite MT scores in {part.name}")
        dfs.append(df.select(KEYS).with_columns(r4_multitask_et=pl.Series(sc, dtype=pl.Float32)))
        print(f"[r4_mt_off] scored {part.name} ({df.height} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
        del df
        gc.collect()

    pl.concat(dfs).write_parquet(out_path)
    print(f"[r4_mt_off] Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
