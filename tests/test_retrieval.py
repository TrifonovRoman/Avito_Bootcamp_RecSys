import json
from pathlib import Path

import polars as pl
import pytest

from recsys.retrieval.covis import retrieve_covis
from recsys.retrieval.graph_cf import retrieve_graph_cf
from recsys.retrieval.personal import retrieve_personal_and_seeds
from recsys.retrieval.stats import build_or_load_item_stats, retrieve_fresh_pop


def test_retrieval_pipeline_leak_free(tmp_path, monkeypatch):
    # Build synthetic shards and split directory
    from recsys import data
    from recsys.data import DAY, HOUR, MESSAGE, TIME

    T = -4 * DAY
    rows = [
        # Group (10, 1): user 1 views 100, 101; user 2 views 100, 102 and messages 102
        (1, 100, "view", T - 2 * HOUR, 10, 50, 1),
        (1, 101, "favorite", T - 5 * HOUR, 10, 50, 1),
        (2, 100, "view", T - 3 * HOUR, 10, 50, 1),
        (2, 102, "view", T - 2 * HOUR - 60_000_000, 10, 50, 1),
        (2, 102, MESSAGE, T - 2 * HOUR, 10, 50, 1),
        # User 3 views 100, 102, 103
        (3, 100, "view", T - 10 * HOUR, 10, 50, 1),
        (3, 102, "view", T - 9 * HOUR, 10, 50, 1),
        (3, 103, "view", T - 8 * HOUR, 10, 50, 1),
        # Future leak item 999 > T must be ignored!
        (2, 999, "view", T + 1, 10, 50, 1),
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

    split_dir = proc / "dev2"
    (split_dir / "catalog").mkdir(parents=True)
    cat = (
        df.filter(pl.col(TIME) <= T)
        .group_by("item_id")
        .agg(
            pl.col("microcat_id", "region_id", "location_id").last(),
            pl.len().alias("events"),
            (pl.col("event_type") == "view").sum().alias("views"),
            pl.col(TIME).max().alias("last_seen"),
        )
    )
    cat.write_parquet(split_dir / "catalog/0.parquet")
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
    df.filter((pl.col("user_id") == 1) & (pl.col(TIME) <= T)).select(
        "user_id", "item_id", "event_type", TIME
    ).write_parquet(split_dir / "user_history.parquet")
    pl.DataFrame(schema={"user_id": pl.Int32, "item_id": pl.Int32}).write_parquet(
        split_dir / "blocked.parquet"
    )
    (split_dir / "manifest.json").write_text(
        json.dumps({"signature": {"split": "dev2"}, "cutoff_us": T})
    )

    monkeypatch.setattr(data, "CACHE", proc)
    monkeypatch.setattr("recsys.retrieval.stats.CACHE", proc)
    monkeypatch.setattr("recsys.retrieval.stats.ROOT", tmp_path)
    monkeypatch.setattr("recsys.retrieval.covis.split_cache_dir", lambda d: tmp_path / "cache")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

    stats = build_or_load_item_stats(split_dir)
    assert 999 not in stats["item_id"].to_list()

    blocked = {}
    pop_its, _ = retrieve_fresh_pop(req, stats, blocked, top_k=10)
    assert 100 not in pop_its[0] and 102 in pop_its[0]

    pers_its, _, seeds = retrieve_personal_and_seeds(split_dir, req, stats, blocked, top_k=10)
    assert pers_its[0] == [101]

    cov_its, _, _ = retrieve_covis(split_dir, req, seeds, stats, blocked, top_k=10)
    assert 102 in cov_its[0]

    rp3_its, _, ease_its, _ = retrieve_graph_cf(split_dir, req, seeds, stats, blocked, top_k=10)
    assert 102 in rp3_its[0]
    assert len(ease_its) == 1

    # Also test new multi-signal graph_cf_all & global embeddings
    from recsys.retrieval.embeddings import retrieve_global_embeddings
    from recsys.retrieval.graph_cf import retrieve_graph_cf_all

    monkeypatch.setattr("recsys.retrieval.embeddings.split_cache_dir", lambda d: tmp_path / "cache")

    gcf = retrieve_graph_cf_all(split_dir, req, seeds, stats, blocked, top_k=10)
    assert 102 in gcf["rp3_msg"][0][0]
    assert 102 in gcf["rp3_multihop"][0][0]
    assert len(gcf["rp3_anchor"][0]) == 1

    emb_its, _, _, _, _ = retrieve_global_embeddings(split_dir, req, stats, blocked, top_k=10)
    assert len(emb_its) == 1


def test_multishard_numeric_order_and_covis_units(tmp_path, monkeypatch):
    """Ensure >=11 shards align numerically with catalog/0..10.parquet and 5m pairs get >0 weight."""
    from recsys import data
    from recsys.data import DAY, HOUR, MESSAGE, TIME

    T = -4 * DAY
    # Use 12 shards so lexicographical order ('0','1','10','11','2'...) differs from numeric order
    n_shards = 12
    rows = []
    for item_id in range(0, 24):
        rows.append((10, item_id, "view", T - 5 * 60 * 1_000_000, 1, 1, 1))
        rows.append((11, item_id, "view", T - 10 * 60 * 1_000_000, 1, 1, 1))
    df = pl.DataFrame(
        rows,
        schema=["user_id", "item_id", "event_type", TIME, "microcat_id", "location_id", "region_id"],
        orient="row",
    ).with_columns(pl.col("event_type").cast(pl.Enum(["view", "favorite", MESSAGE])))

    proc = tmp_path / "processed"
    shards_dir = proc / "shards"
    part = pl.PartitionBy(shards_dir, key={"shard": pl.col("item_id") % n_shards}, include_key=False)
    shards_dir.mkdir(parents=True)
    df.lazy().sink_parquet(part, mkdir=True)
    (shards_dir / "manifest.json").write_text(json.dumps({"sha256": "dummy", "n": n_shards}))

    split_dir = proc / "dev2"
    (split_dir / "catalog").mkdir(parents=True)
    for idx, shard_p in enumerate(sorted(shards_dir.glob("shard=*"))):
        pl.scan_parquet(shard_p / "*.parquet").group_by("item_id").agg(
            pl.col("microcat_id", "region_id", "location_id").last(),
            pl.len().alias("events"),
            (pl.col("event_type") == "view").sum().alias("views"),
            pl.col(TIME).max().alias("last_seen"),
        ).collect().write_parquet(split_dir / f"catalog/{idx}.parquet")

    req = pl.DataFrame(
        {
            "request_id": ["10_0"],
            "user_id": [10],
            "anchor_item_id": [0],
            "anchor_view_offset_us": [T - 5 * 60 * 1_000_000],
            "microcat_id": [1],
            "region_id": [1],
        }
    )
    req.write_parquet(split_dir / "requests.parquet")
    df.filter(pl.col("user_id") == 10).select(
        "user_id", "item_id", "event_type", TIME, "microcat_id", "location_id", "region_id"
    ).write_parquet(
        split_dir / "user_history.parquet"
    )
    pl.DataFrame(schema={"user_id": pl.Int32, "item_id": pl.Int32}).write_parquet(
        split_dir / "blocked.parquet"
    )
    (split_dir / "manifest.json").write_text(
        json.dumps({"signature": {"split": "dev2"}, "cutoff_us": T})
    )

    monkeypatch.setattr(data, "CACHE", proc)
    monkeypatch.setattr("recsys.retrieval.stats.CACHE", proc)
    monkeypatch.setattr("recsys.retrieval.stats.ROOT", tmp_path)
    monkeypatch.setattr("recsys.retrieval.covis.split_cache_dir", lambda d: tmp_path / "cache")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

    stats = build_or_load_item_stats(split_dir)
    assert stats.height == 24
    assert (stats["views_14d"] == 2).all()

    _, _, seeds = retrieve_personal_and_seeds(split_dir, req, stats, {}, top_k=10)
    cov_its, cov_scs, cov_comp = retrieve_covis(split_dir, req, seeds, stats, {}, top_k=10)
    assert len(cov_its[0]) > 0
    # Verify covis_short (|dt| <= 1h) is strictly > 0 for 5-minute separated interactions
    assert any(comp[0] > 0.0 for comp in cov_comp[0].values())
