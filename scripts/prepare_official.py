"""Prepare the active catalog and request histories for SetRank inference."""

import json
import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl

from recsys.data import (
    CACHE,
    DAY,
    GROUP,
    MESSAGE,
    PAIR,
    ROOT,
    TIME,
    create_shards,
    fingerprint,
    raw,
)


def main():
    create_shards()
    dest = ROOT / "artifacts/train_splits/official"
    (dest / "catalog").mkdir(parents=True, exist_ok=True)
    catalog = pl.read_parquet(raw("catalog")).drop_nulls(GROUP)
    req = pl.read_parquet(raw("requests")).join(
        catalog.select("item_id", *GROUP),
        left_on="anchor_item_id",
        right_on="item_id",
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    if sum(req.null_count().row(0)):
        raise ValueError("Missing anchor metadata")
    req.write_parquet(dest / "requests.parquet")
    past = (
        pl.scan_parquet(raw("history"))
        .filter(pl.col(TIME) <= 0)
        .join(req.lazy().select("user_id").unique(), on="user_id", how="semi")
        .collect(engine="streaming")
    )
    past.write_parquet(dest / "user_history.parquet")
    past.filter(pl.col("event_type") == MESSAGE).select(PAIR).unique().write_parquet(
        dest / "blocked.parquet"
    )
    shards = sorted((CACHE / "shards").glob("shard=*"))
    parts = catalog.with_columns(shard=pl.col("item_id") % len(shards)).partition_by(
        "shard", as_dict=True, include_key=False
    )
    cold = 0
    for idx, shard in enumerate(shards):
        counts = (
            pl.scan_parquet(shard / "*.parquet")
            .filter(pl.col(TIME) <= 0)
            .group_by("item_id")
            .agg(
                pl.len().alias("events"),
                (pl.col("event_type") == "view").sum().alias("views"),
                pl.col(TIME).max().alias("last_seen"),
            )
            .collect()
        )
        key = int(shard.name.split("=")[1])
        frame = parts.pop((key,)).join(counts, on="item_id", how="left")
        cold += frame["events"].null_count()
        frame.with_columns(
            pl.col("events", "views").fill_null(0),
            pl.col("last_seen").fill_null(-28 * DAY),
        ).write_parquet(dest / f"catalog/{idx}.parquet")
    sig = {
        "split": "official",
        "builder": fingerprint(ROOT / "scripts/prepare_official.py"),
    }
    sig.update(
        {name: fingerprint(raw(name)) for name in ("catalog", "requests", "history")}
    )
    (dest / "manifest.json").write_text(json.dumps({"signature": sig, "cutoff_us": 0}))
    print("Requests, catalog, items without history:", req.height, catalog.height, cold)


if __name__ == "__main__":
    main()
