import json
import tempfile
import time
from pathlib import Path

import polars as pl

from .data import (
    CACHE,
    CFG,
    DAY,
    GROUP,
    HOUR,
    MESSAGE,
    PAIR,
    TIME,
    anchors,
    create_shards,
    fingerprint,
    history,
    raw,
    sample_users,
)


def prepare(split):
    start = time.perf_counter()
    create_shards()
    cutoff = CFG["cutoff_days"][split] * DAY
    dest = CACHE / split
    signature = {
        "config": CFG,
        "split": split,
        "history": json.loads((CACHE / "shards/manifest.json").read_text()),
        "builder": [
            fingerprint(Path(__file__).with_name(f)) for f in ("data.py", "splits.py")
        ],
    }
    if dest.exists():
        if json.loads((dest / "manifest.json").read_text())["signature"] != signature:
            raise ValueError(f"Stale split. Move {dest} aside before rebuilding.")
        return
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        stage = Path(temp) / split
        catalog_dir = stage / "catalog"
        catalog_dir.mkdir(parents=True)
        for idx, part in enumerate(sorted((CACHE / "shards").glob("shard=*"))):
            events = pl.scan_parquet(part / "*.parquet").filter(pl.col(TIME) <= cutoff)
            # Resolve metadata jointly from the last event, also deterministically for ties.
            frame = (
                events.sort(["item_id", TIME, *GROUP, "location_id"])
                .group_by("item_id")
                .agg(
                    pl.col(*GROUP, "location_id").last(),
                    pl.len().alias("events"),
                    (pl.col("event_type") == "view").sum().alias("views"),
                    pl.col(TIME).max().alias("last_seen"),
                )
            )
            frame.collect().write_parquet(catalog_dir / f"{idx}.parquet")
        catalog = pl.scan_parquet(catalog_dir / "*.parquet")
        sampled = history(split).filter(sample_users(CFG["user_sample_modulus"]))
        recent = sampled.filter(
            (pl.col("event_type") == "view")
            & (pl.col(TIME) >= cutoff - CFG["anchor_hours"] * HOUR)
        )
        views = recent.select(*PAIR, TIME).join(
            catalog.select("item_id", *GROUP), on="item_id"
        )
        requests = anchors(views.collect(engine="streaming"))
        requests.write_parquet(stage / "requests.parquet")
        users = requests.lazy().select("user_id").unique()
        past = sampled.join(users, on="user_id", how="semi").collect(engine="streaming")
        past.write_parquet(stage / "user_history.parquet")
        blocked = past.filter(pl.col("event_type") == MESSAGE).select(PAIR).unique()
        blocked.write_parquet(stage / "blocked.parquet")
        future = (
            pl.scan_parquet(raw("history"))
            .filter(
                (pl.col(TIME) > cutoff)
                & (pl.col(TIME) <= cutoff + CFG["horizon_hours"] * HOUR)
                & (pl.col("event_type") == MESSAGE)
            )
            .join(users, on="user_id", how="semi")
            .select(*PAIR, *GROUP)
            .unique()
            .collect(engine="streaming")
        )
        # Diagnostic independent of availability: use event-side group only in this count.
        hypothetical = (
            future.join(requests, on=["user_id", *GROUP])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(blocked, on=PAIR, how="anti")
            .select("request_id", "item_id")
            .unique()
        )
        targets = (
            future.lazy()
            .select(PAIR)
            .unique()
            .join(catalog.select("item_id", *GROUP), on="item_id")
            .join(requests.lazy(), on=["user_id", *GROUP])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(blocked.lazy(), on=PAIR, how="anti")
            .select("request_id", "item_id")
            .collect(engine="streaming")
        )
        targets.write_parquet(stage / "targets.parquet")
        manifest = {
            "signature": signature,
            "cutoff_us": cutoff,
            "requests": requests.height,
            "users": users.collect().height,
            "positive_requests": targets["request_id"].n_unique(),
            "targets": targets.height,
            "event_group_potential": hypothetical.height,
            "unavailable_or_changed": hypothetical.join(
                targets, on=["request_id", "item_id"], how="anti"
            ).height,
            "build_seconds": time.perf_counter() - start,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(dest)
