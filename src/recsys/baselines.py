"""Three deterministic reference rankers. None reads targets."""

from collections import defaultdict
from itertools import chain

import polars as pl

from .data import CFG, GROUP, HOUR, MESSAGE, TIME


def recommend(directory, model, config):
    req = pl.read_parquet(directory / "requests.parquet")
    depth = CFG["retrieval_depth"]
    catalog = pl.scan_parquet(directory / "catalog/*.parquet").drop_nulls(GROUP)
    blocked = defaultdict(set)
    for user, item in pl.read_parquet(directory / "blocked.parquet").iter_rows():
        blocked[user].add(item)
    personal = defaultdict(list)
    if model in ("history", "hybrid", "history_anchor"):
        interactions = pl.scan_parquet(directory / "user_history.parquet").join(
            catalog.select("item_id", *GROUP), on="item_id", suffix="_snapshot"
        )
        # Rank by the as-of catalog group, including items that moved since the event.
        interactions = interactions.select(
            "user_id",
            "item_id",
            TIME,
            "event_type",
            *[pl.col(g + "_snapshot").alias(g) for g in GROUP],
        )
        if model == "history_anchor":
            interactions = interactions.join(
                req.lazy().select("user_id", *GROUP, "anchor_view_offset_us"),
                on=["user_id", *GROUP],
            ).filter(pl.col(TIME) <= pl.col("anchor_view_offset_us"))
        recent = (
            interactions.filter(pl.col("event_type") != MESSAGE)
            .with_columns(
                priority=pl.col(TIME)
                + (pl.col("event_type") == "favorite").cast(pl.Int64)
                * config["favorite_bonus_hours"]
                * HOUR
            )
            .group_by("user_id", "item_id", *GROUP)
            .agg(pl.col("priority").max())
            .sort(["priority", "item_id"], descending=[True, False])
            .select("user_id", *GROUP, "item_id")
            .collect(engine="streaming")
        )
        for user, cat, region, item in recent.iter_rows():
            personal[user, cat, region].append(item)
    popular = {}
    if model in ("popularity", "hybrid"):
        # This prefix guarantees depth survivors after removing all possible user exclusions.
        prefix = depth + 1 + max(map(len, blocked.values()), default=0)
        groups = req.lazy().select(GROUP).unique()
        pool = (
            catalog.join(groups, on=GROUP, how="semi")
            .select(*GROUP, "item_id", "views")
            .sort(["views", "item_id"], descending=[True, False])
            .group_by(GROUP)
            .agg(pl.col("item_id").head(prefix))
            .collect(engine="streaming")
        )
        popular = {(c, r): items for c, r, items in pool.iter_rows()}
    ranks = []
    for user, anchor, cat, region in req.select(
        "user_id", "anchor_item_id", *GROUP
    ).iter_rows():
        excluded = blocked[user] | {anchor}
        history_items = personal.get((user, cat, region), ())
        ranked = chain(history_items, popular.get((cat, region), ()))
        result = []
        for item in ranked:
            if item in excluded:
                continue
            result.append(item)
            excluded.add(item)
            if len(result) == depth:
                break
        ranks.append(result)
    return req.select("request_id").with_columns(
        pl.Series("item_ids", ranks, dtype=pl.List(pl.Int32))
    )
