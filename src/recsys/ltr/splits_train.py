"""Historical pseudo-split generator strictly before dev1 (-8d) for leak-free LTR training."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import polars as pl

from ..data import (
    CACHE,
    CFG,
    DAY,
    GROUP,
    HOUR,
    MESSAGE,
    PAIR,
    ROOT,
    TIME,
    anchors,
    create_shards,
    fingerprint,
    raw,
)

TRAIN_SPLITS_DIR = ROOT / "artifacts/train_splits"


def prepare_train_slice(
    name: str,
    cutoff_days: int,
    *,
    positive_only: bool = True,
    user_modulus: int = 1,
    allow_dev2_study: bool = False,
) -> Path:
    """Create a historical split at cutoff_days matching data/processed/<split>/ schema.

    Uses strictly events <= cutoff_days * DAY for catalog, requests, user_history, and blocked,
    and targets in (cutoff, cutoff + 24h].
    """
    max_cutoff = -5 if allow_dev2_study else -9
    if cutoff_days > max_cutoff:
        raise ValueError(
            f"Training slice cutoff_days={cutoff_days} must be <= {max_cutoff}."
        )
    start = time.perf_counter()
    create_shards()
    cutoff = cutoff_days * DAY
    dest = TRAIN_SPLITS_DIR / name
    TRAIN_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    signature = {
        "config": CFG,
        "split": f"train_{name}",
        "cutoff_days": cutoff_days,
        "positive_only": positive_only,
        "user_modulus": user_modulus,
        "history": json.loads((CACHE / "shards/manifest.json").read_text()),
        "builder": fingerprint(Path(__file__)),
    }
    if dest.exists() and (dest / "manifest.json").exists():
        if json.loads((dest / "manifest.json").read_text()).get("signature") == signature:
            return dest

    with tempfile.TemporaryDirectory(dir=TRAIN_SPLITS_DIR) as temp:
        stage = Path(temp) / name
        catalog_dir = stage / "catalog"
        catalog_dir.mkdir(parents=True)

        shards = sorted((CACHE / "shards").glob("shard=*"))
        for idx, part in enumerate(shards):
            events = pl.scan_parquet(part / "*.parquet").filter(pl.col(TIME) <= cutoff)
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
        hist = pl.scan_parquet(raw("history")).filter(pl.col(TIME) <= cutoff)
        if user_modulus > 1:
            hist = hist.filter(pl.col("user_id").hash(seed=CFG["seed"]) % user_modulus == 0)

        recent = hist.filter(
            (pl.col("event_type") == "view")
            & (pl.col(TIME) >= cutoff - CFG["anchor_hours"] * HOUR)
        )
        views = recent.select(*PAIR, TIME).join(
            catalog.select("item_id", *GROUP), on="item_id"
        )
        requests = anchors(views.collect(engine="streaming"))

        # Future window targets in (cutoff, cutoff + 24h]
        users_all = requests.lazy().select("user_id").unique()
        past_blocked = (
            hist.join(users_all, on="user_id", how="semi")
            .filter(pl.col("event_type") == MESSAGE)
            .select(PAIR)
            .unique()
            .collect(engine="streaming")
        )
        future = (
            pl.scan_parquet(raw("history"))
            .filter(
                (pl.col(TIME) > cutoff)
                & (pl.col(TIME) <= cutoff + CFG["horizon_hours"] * HOUR)
                & (pl.col("event_type") == MESSAGE)
            )
            .join(users_all, on="user_id", how="semi")
            .select(*PAIR)
            .unique()
            .collect(engine="streaming")
        )
        targets = (
            future.lazy()
            .join(catalog.select("item_id", *GROUP), on="item_id")
            .join(requests.lazy(), on=["user_id", *GROUP])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(past_blocked.lazy(), on=PAIR, how="anti")
            .select("request_id", "item_id")
            .collect(engine="streaming")
        )

        if positive_only:
            pos_reqs = targets.select("request_id").unique()
            requests = requests.join(pos_reqs, on="request_id", how="semi")
        users = requests.lazy().select("user_id").unique()
        past = hist.join(users, on="user_id", how="semi").collect(engine="streaming")
        blocked = past.filter(pl.col("event_type") == MESSAGE).select(PAIR).unique()

        requests.write_parquet(stage / "requests.parquet")
        past.write_parquet(stage / "user_history.parquet")
        blocked.write_parquet(stage / "blocked.parquet")
        targets.write_parquet(stage / "targets.parquet")

        manifest = {
            "signature": signature,
            "cutoff_us": cutoff,
            "requests": requests.height,
            "users": users.collect().height,
            "positive_requests": targets["request_id"].n_unique(),
            "targets": targets.height,
            "build_seconds": time.perf_counter() - start,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if dest.exists():
            import shutil
            shutil.rmtree(dest)
        stage.rename(dest)

    print(
        f"[prepare_train_slice:{name}] cutoff={cutoff_days}d reqs={requests.height} "
        f"pos={targets['request_id'].n_unique()} tgts={targets.height} in {time.perf_counter() - start:.2f}s",
        flush=True,
    )
    return dest
