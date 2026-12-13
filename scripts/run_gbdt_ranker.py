"""Runner for GBDT rankers & ensemble compatible with scripts/experiment.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

from recsys.data import ROOT
from recsys.ltr.train_gbdt import PREDS_DIR, export_top100_predictions


def main() -> None:
    split_dir = Path(os.environ["RECSYS_SPLIT"])
    out_path = Path(os.environ["RECSYS_PREDICTIONS"])
    cfg_path = Path(os.environ["RECSYS_CONFIG"])
    cfg = json.loads(cfg_path.read_text())

    split_name = json.loads((split_dir / "manifest.json").read_text())["signature"]["split"]
    model_name = cfg["model_name"]
    cand_scores_path = PREDS_DIR / model_name / f"{split_name}.parquet"
    if not cand_scores_path.exists():
        raise FileNotFoundError(
            f"Missing candidate scores at {cand_scores_path}; run training first."
        )
    export_top100_predictions(split_dir, cand_scores_path, out_path)


if __name__ == "__main__":
    main()
