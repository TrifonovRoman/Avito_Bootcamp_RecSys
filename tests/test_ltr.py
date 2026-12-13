import json
from pathlib import Path

import numpy as np
import polars as pl

from recsys.ltr.features import build_ltr_features


def test_ltr_features_schema_and_safety(tmp_path, monkeypatch):
    from recsys import data
    from recsys.data import DAY, HOUR, MESSAGE, TIME

    T = -10 * DAY
    rows = [
        (1, 100, "view", T - 2 * HOUR, 10, 50, 1),
        (1, 101, "favorite", T - 5 * HOUR, 10, 50, 1),
        (1, 104, MESSAGE, T - 12 * HOUR, 10, 50, 1),
        (2, 100, "view", T - 3 * HOUR, 10, 50, 1),
        (2, 102, "view", T - 2 * HOUR - 60_000_000, 10, 50, 1),
        (2, 102, MESSAGE, T - 2 * HOUR, 10, 50, 1),
        (3, 100, "view", T - 10 * HOUR, 10, 50, 1),
        (3, 102, "view", T - 9 * HOUR, 10, 50, 1),
        (3, 103, "view", T - 8 * HOUR, 10, 50, 1),
    ]
    df = pl.DataFrame(
        rows,
        schema=["user_id", "item_id", "event_type", TIME, "microcat_id", "location_id", "region_id"],
        orient="row",
    ).with_columns(pl.col("event_type").cast(pl.Enum(["view", "favorite", MESSAGE])))

    proc = tmp_path / "processed"
    shards_dir = proc / "shards"
    (shards_dir / "shard=0").mkdir(parents=True)
    df.write_parquet(shards_dir / "shard=0/0.parquet")
    (shards_dir / "manifest.json").write_text(json.dumps({"sha256": "dummy", "n": 1}))

    split_dir = proc / "train_m10"
    (split_dir / "catalog").mkdir(parents=True)
    df.group_by("item_id").agg(
        pl.col("microcat_id", "region_id", "location_id").last(),
        pl.len().alias("events"),
        (pl.col("event_type") == "view").sum().alias("views"),
        pl.col(TIME).max().alias("last_seen"),
    ).write_parquet(split_dir / "catalog/0.parquet")

    req = pl.DataFrame(
        {
            "request_id": ["1_100"],
            "user_id": [1],
            "anchor_item_id": [100],
            "anchor_view_offset_us": [T - 2 * HOUR],
            "microcat_id": [10],
            "region_id": [1],
        }
    )
    req.write_parquet(split_dir / "requests.parquet")
    df.filter(pl.col("user_id") == 1).select(
        "user_id", "item_id", "event_type", TIME, "microcat_id", "location_id", "region_id"
    ).write_parquet(split_dir / "user_history.parquet")
    pl.DataFrame({"user_id": [1], "item_id": [104]}, schema={"user_id": pl.Int32, "item_id": pl.Int32}).write_parquet(
        split_dir / "blocked.parquet"
    )
    pl.DataFrame({"request_id": ["1_100"], "item_id": [102]}).write_parquet(
        split_dir / "targets.parquet"
    )
    (split_dir / "manifest.json").write_text(
        json.dumps({"signature": {"split": "train_m10"}, "cutoff_us": T})
    )

    monkeypatch.setattr(data, "CACHE", proc)
    monkeypatch.setattr("recsys.retrieval.stats.CACHE", proc)
    monkeypatch.setattr("recsys.retrieval.stats.ROOT", tmp_path)
    monkeypatch.setattr("recsys.retrieval.covis.split_cache_dir", lambda d: tmp_path / "cache")
    monkeypatch.setattr("recsys.retrieval.embeddings.split_cache_dir", lambda d: tmp_path / "cache")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

    out_pq = tmp_path / "ltr.parquet"
    build_ltr_features(split_dir, out_pq, max_cands=50, include_labels=True)
    res = pl.read_parquet(out_pq)
    assert res.height >= 2
    # Anchor 100 and blocked 104 must not appear
    items = set(res["item_id"].to_list())
    assert 100 not in items
    assert 104 not in items
    assert 102 in items
    assert res.filter(pl.col("item_id") == 102)["label"].item() == 1
    assert res.filter(pl.col("item_id") == 101)["label"].item() == 0

    f_cols = [c for c in res.columns if c not in ("request_id", "item_id", "label")]
    assert len(f_cols) >= 85
    arr = res.select(f_cols).to_numpy()
    assert np.isfinite(arr).all()

    # Verify v2 enricher on the same synthetic slice
    from recsys.ltr import features_v2
    monkeypatch.setattr(features_v2, "LTR_CACHE", tmp_path)
    monkeypatch.setattr(features_v2, "LTR_CACHE_V2", tmp_path / "v2")
    monkeypatch.setattr(features_v2, "_slice_split_dir", lambda name: split_dir)
    monkeypatch.setattr("recsys.ltr.features_v2.split_cache_dir", lambda d: tmp_path / "cache")

    # Build base cache at tmp_path / "train_m10.parquet"
    import shutil
    shutil.copy(out_pq, tmp_path / "train_m10.parquet")
    v2_pq = features_v2.enrich_slice_v2("train_m10", force=True)
    v2 = pl.read_parquet(v2_pq)
    v2_cols = [c for c in v2.columns if c not in ("request_id", "item_id", "label")]
    assert len(v2_cols) >= 150
    assert np.isfinite(v2.select(v2_cols).to_numpy()).all()
