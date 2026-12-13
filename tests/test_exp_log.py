import json
from pathlib import Path

import polars as pl
import pytest

from recsys.exp_log import append_experiment, paired_bootstrap


def test_exp_log_and_bootstrap(tmp_path, monkeypatch):
    # Create dummy split
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    pl.DataFrame(
        {
            "request_id": ["q1", "q2"],
            "user_id": [10, 20],
            "anchor_item_id": [1, 2],
            "anchor_view_offset_us": [-100, -100],
            "microcat_id": [5, 5],
            "region_id": [1, 1],
        }
    ).write_parquet(split_dir / "requests.parquet")
    pl.DataFrame({"request_id": ["q1"], "item_id": [3]}).write_parquet(
        split_dir / "targets.parquet"
    )
    pl.DataFrame(
        {
            "user_id": [10],
            "item_id": [3],
            "event_type": ["view"],
            "event_time_offset_us": [-200],
        }
    ).write_parquet(split_dir / "user_history.parquet")

    pa = tmp_path / "a.parquet"
    pb = tmp_path / "b.parquet"
    pl.DataFrame({"request_id": ["q1", "q2"], "item_ids": [[4, 3], [5]]}).write_parquet(pa)
    pl.DataFrame({"request_id": ["q1", "q2"], "item_ids": [[3, 4], [5]]}).write_parquet(pb)

    boot = paired_bootstrap(split_dir, pa, pb, n_boot=50, seed=42)
    assert boot["delta_ndcg_at_10"] > 0
    assert boot["seen_pos_count"] == 1
    assert boot["unseen_pos_count"] == 0
