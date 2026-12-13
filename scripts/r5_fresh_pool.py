"""Build 130-feature expanded pools for fresh splits train_m7, train_m6, val_m5."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r4_build_pool as r4p

from recsys.data import ROOT

ART = ROOT / "artifacts"
FRESH_SPLITS = ("train_m7", "train_m6", "val_m5")

_orig_split_dir = r4p.split_dir
_orig_source_paths = r4p.source_paths


def _split_dir(name: str) -> Path:
    if name in FRESH_SPLITS:
        return ART / "train_splits" / name
    return _orig_split_dir(name)


def _source_paths(name: str) -> tuple[Path, Path, Path, Path]:
    if name in FRESH_SPLITS:
        t_dir = ART / "round5/sources/tower"
        s_dir = ART / "round5/sources/sessions"
        return (
            ART / "growth/tower/model.pt",
            t_dir / f"full_{name}.parquet",
            s_dir / f"{name}.parquet",
            s_dir / f"{name}_parts",
        )
    return _orig_source_paths(name)


r4p.split_dir = _split_dir
r4p.source_paths = _source_paths


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="*", default=list(FRESH_SPLITS))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    for s in args.splits:
        r4p.build_split(s, force=args.force)
        gc.collect()


if __name__ == "__main__":
    main()
