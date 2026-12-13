"""Generate strictly chronological Two-Tower and Session pools for train_m13 and train_m12."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import growth_sessions as gs
import growth_tower as gt

from recsys.data import ROOT

SRC_ROOT = ROOT / "artifacts/round4/sources"


def main() -> None:
    SRC_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Strictly chronological Two-Tower for train_m13 (trained on m14 only)
    d13 = SRC_ROOT / "tower_m13"
    if not (d13 / "full_train_m13.parquet").exists():
        d13.mkdir(parents=True, exist_ok=True)
        print("[r4_prep] Fitting Two-Tower on [14] -> scoring train_m13", flush=True)
        gt.fit_and_score(d13, False, [14], ["train_m13"])
    else:
        print("[r4_prep] tower_m13 already exists, skipping.", flush=True)

    # 2. Strictly chronological Two-Tower for train_m12 (trained on m14, m13)
    d12 = SRC_ROOT / "tower_m12"
    if not (d12 / "full_train_m12.parquet").exists():
        d12.mkdir(parents=True, exist_ok=True)
        print("[r4_prep] Fitting Two-Tower on [14, 13] -> scoring train_m12", flush=True)
        gt.fit_and_score(d12, False, [14, 13], ["train_m12"])
    else:
        print("[r4_prep] tower_m12 already exists, skipping.", flush=True)

    # 3. Unsupervised Session-based retrieval for train_m13 and train_m12 (14d window up to cutoff)
    sess_dir = SRC_ROOT / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    gs.OUT = sess_dir
    for split in ("train_m13", "train_m12"):
        if not (sess_dir / f"{split}.parquet").exists():
            print(f"[r4_prep] Building sessions for {split} (first_day=-27)", flush=True)
            gs.build(split, first_day=-27)
        else:
            print(f"[r4_prep] sessions/{split} already exists, skipping.", flush=True)

    print("[r4_prep] All strictly chronological retrieval sources ready!", flush=True)


if __name__ == "__main__":
    main()
