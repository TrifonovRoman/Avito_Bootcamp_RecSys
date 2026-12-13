"""Enrich an existing LTR slice with v2 features into an output directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

from recsys.data import ROOT
from recsys.ltr.features_v2 import LTR_CACHE_V2, enrich_slice_v2
from recsys.ltr.train_gbdt import LTR_CACHE


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--in-dir", type=Path, default=LTR_CACHE)
    p.add_argument("--out-dir", type=Path, default=LTR_CACHE_V2)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    enrich_slice_v2(args.name, in_dir=args.in_dir, out_dir=args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
