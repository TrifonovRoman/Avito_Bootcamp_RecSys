"""Build a single LTR feature table (and historical pseudo-split if requested)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

from recsys.data import CACHE, ROOT
from recsys.ltr.features import build_ltr_features
from recsys.ltr.splits_train import prepare_train_slice


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="Slice name: train_m14, val_m9, dev1, dev2, ...")
    p.add_argument("--cutoff-days", type=int, default=None, help="Historical cutoff days (<= -9)")
    p.add_argument("--max-cands", type=int, default=180)
    p.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/ltr_cache")
    p.add_argument("--expanded-pool", action="store_true")
    p.add_argument("--include-labels", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_path = args.out_dir / f"{args.name}.parquet"
    if out_path.exists() and not args.force:
        print(f"[build_ltr_slice] {out_path} already exists, skipping.", flush=True)
        return

    if args.cutoff_days is not None:
        split_dir = prepare_train_slice(args.name, args.cutoff_days, positive_only=True)
        include_labels = True
    elif (CACHE / args.name).exists():
        split_dir = CACHE / args.name
        include_labels = bool(args.include_labels)
    else:
        split_dir = ROOT / "artifacts/train_splits" / args.name
        include_labels = bool(args.include_labels)

    build_ltr_features(
        split_dir,
        out_path,
        max_cands=args.max_cands,
        include_labels=include_labels,
        expanded_pool=args.expanded_pool,
    )


if __name__ == "__main__":
    main()
