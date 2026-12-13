"""Standalone LightGBM runtime for the expanded-pool experiment."""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["POLARS_MAX_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

SEED = 2027


def run(dest, paths):
    rows = []
    for p in paths:
        with np.load(p) as d:
            rows.append(
                tuple(d[k] for k in ("x", "y", "sizes", "user_fold", "features"))
            )
    features = rows[-1][4].tolist()
    x, y, group = (np.concatenate([row[i] for row in rows]) for i in range(3))
    valid_group = np.concatenate(
        [np.zeros(len(row[2]), dtype=bool) for row in rows[:-1]] + [rows[-1][3]]
    )
    valid = valid_group.repeat(group)
    excluded_group = np.concatenate(
        [row[3] for row in rows[:-1]] + [np.zeros(len(rows[-1][2]), dtype=bool)]
    )
    excluded = excluded_group.repeat(group)
    del rows
    offsets = np.r_[0, np.cumsum(group)]
    train_mask = ~(valid | excluded)
    train_groups = np.add.reduceat(train_mask.astype(np.int32), offsets[:-1])[
        ~(valid_group | excluded_group)
    ]
    ds = lgb.Dataset(
        x[train_mask], label=y[train_mask], group=train_groups, feature_name=features
    )
    val_ds = lgb.Dataset(
        x[valid], label=y[valid], group=group[valid_group], reference=ds
    )
    model = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "learning_rate": 0.06,
            "num_leaves": 23,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.83,
            "lambda_l2": 4.0,
            "num_threads": 2,
            "verbosity": -1,
            "seed": SEED,
            "force_col_wise": True,
            "deterministic": True,
        },
        ds,
        num_boost_round=300,
        valid_sets=[val_ds],
        callbacks=[
            lgb.early_stopping(28, first_metric_only=True),
            lgb.log_evaluation(10),
        ],
    )
    model.save_model(dest / "lightgbm.txt")
    del ds, val_ds


if __name__ == "__main__":
    destination = Path(sys.argv[2])
    if sys.argv[1] == "train":
        run(destination, sys.argv[3:])
    else:
        booster = lgb.Booster(model_file=str(destination / "lightgbm.txt"))
        if sys.argv[1] == "predict":
            x = np.load(sys.argv[3], mmap_mode="r")
            np.save(sys.argv[4], booster.predict(x, num_threads=2))
