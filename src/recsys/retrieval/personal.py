"""Enhanced personal history retriever and seed extractor."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import polars as pl

from ..data import GROUP, HOUR, MESSAGE, TIME


def retrieve_personal_and_seeds(
    split_dir: Path,
    req: pl.DataFrame,
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    top_k: int = 100,
    max_seeds: int = 15,
) -> tuple[
    list[list[int]],
    list[list[float]],
    list[list[tuple[int, float]]],
]:
    """Return personal top-K candidates/scores AND user group seeds (including messages).

    Seeds are tuples (item_id, weight) where anchor gets an extra boost and
    previously interacted items (views, favorites, messages) in the same
    (microcat_id, region_id) are weighted by event type and recency.
    """
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])

    uh = pl.read_parquet(split_dir / "user_history.parquet")
    cat_sub = item_stats.select(
        "item_id", *GROUP, "location_id", "recency_hours", "conv_rate"
    )

    # Map anchor locations
    anc_locs = dict(
        req.select("anchor_item_id")
        .unique()
        .join(
            cat_sub.select(pl.col("item_id").alias("anchor_item_id"), "location_id"),
            on="anchor_item_id",
        )
        .iter_rows()
    )

    # Join user_history with snapshot catalog attributes (use suffix to ensure as-of catalog group!)
    uh_cat = (
        uh.select("user_id", "item_id", "event_type", TIME)
        .join(cat_sub, on="item_id", how="inner")
        .with_columns(
            hours_ago=((cutoff - pl.col(TIME)).cast(pl.Float64) / HOUR).clip(lower_bound=0.0)
        )
    )

    # 1) Personal candidates (view/favorite, excluding MESSAGE)
    pers_agg = (
        uh_cat.filter(pl.col("event_type") != MESSAGE)
        .group_by("user_id", *GROUP, "item_id")
        .agg(
            (pl.col("event_type") == "view").sum().alias("n_views"),
            (pl.col("event_type") == "favorite").sum().alias("n_favs"),
            pl.col("hours_ago").min().alias("min_hours_ago"),
            pl.col(TIME)
            .filter(pl.col("event_type") == "favorite")
            .max()
            .alias("last_fav_t"),
            pl.col("recency_hours").first().alias("item_recency_h"),
            pl.col("conv_rate").first().alias("conv_rate"),
            pl.col("location_id").first().alias("item_loc"),
        )
        .with_columns(
            has_fav=(pl.col("n_favs") > 0).cast(pl.Float64),
            is_repeat=(pl.col("n_views") >= 2).cast(pl.Float64),
            fav_hours_ago=pl.when(pl.col("last_fav_t").is_not_null())
            .then(((cutoff - pl.col("last_fav_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .otherwise(1e6),
        )
        .with_columns(
            # Score reflecting EDA conversion rates: repeat + fav synergy + recency + item freshness
            score=(
                (1.0 + 0.65 * pl.col("is_repeat") + 0.35 * (pl.col("n_views").cast(pl.Float64).log1p()))
                * (1.0 + 1.15 * pl.col("has_fav") + 0.65 * pl.col("has_fav") * pl.col("is_repeat"))
                * (
                    (-pl.col("min_hours_ago") / 24.0).exp()
                    + 0.35 * (-pl.col("fav_hours_ago") / 48.0).exp()
                )
                * (0.7 + 0.3 * (-pl.col("item_recency_h") / 96.0).exp())
                * (1.0 + 2.0 * pl.col("conv_rate").cast(pl.Float64))
            )
        )
        .sort(["score", "item_id"], descending=[True, False])
    )

    pers_map: dict[tuple[int, int, int], list[tuple[int, float, int]]] = defaultdict(list)
    for u, cat, reg, it, sc, loc in pers_agg.select(
        "user_id", *GROUP, "item_id", "score", "item_loc"
    ).iter_rows():
        pers_map[(u, cat, reg)].append((it, float(sc), loc))

    # 2) Seeds per (user_id, microcat_id, region_id) INCLUDING first_text_message items
    seed_agg = (
        uh_cat.with_columns(
            ev_w=pl.when(pl.col("event_type") == MESSAGE)
            .then(3.5)
            .when(pl.col("event_type") == "favorite")
            .then(2.0)
            .otherwise(1.0)
        )
        .with_columns(
            seed_w=pl.col("ev_w") * (-pl.col("hours_ago") / 24.0).exp()
        )
        .group_by("user_id", *GROUP, "item_id")
        .agg(pl.col("seed_w").sum().alias("seed_w"), pl.col(TIME).max().alias("last_t"))
        .sort(["last_t", "seed_w"], descending=[True, True])
    )
    seed_map: dict[tuple[int, int, int], list[tuple[int, float]]] = defaultdict(list)
    for u, cat, reg, it, w in seed_agg.select(
        "user_id", *GROUP, "item_id", "seed_w"
    ).iter_rows():
        lst = seed_map[(u, cat, reg)]
        if len(lst) < max_seeds:
            lst.append((it, float(w)))

    all_items: list[list[int]] = []
    all_scores: list[list[float]] = []
    all_seeds: list[list[tuple[int, float]]] = []

    for user, anchor, anc_t, cat, reg in req.select(
        "user_id", "anchor_item_id", "anchor_view_offset_us", *GROUP
    ).iter_rows():
        excl = blocked.get(user, set()) | {anchor}
        anc_loc = anc_locs.get(anchor)
        cands = pers_map.get((user, cat, reg), [])
        items: list[int] = []
        scores: list[float] = []
        scored: list[tuple[float, int]] = []
        for it, sc, loc in cands:
            if it in excl:
                continue
            mult = 1.15 if (anc_loc is not None and loc == anc_loc) else 1.0
            scored.append((sc * mult, it))
        if scored:
            scored.sort(key=lambda x: (-x[0], x[1]))
            for sc, it in scored[:top_k]:
                items.append(it)
                scores.append(sc)
        all_items.append(items)
        all_scores.append(scores)

        # Build seeds for collaborative retrieval: anchor gets strong base weight + user seeds
        anc_age_h = max(0.0, (cutoff - anc_t) / HOUR)
        anc_w = 2.0 * math.exp(-anc_age_h / 24.0)
        seeds_dict: dict[int, float] = {anchor: anc_w}
        for it, w in seed_map.get((user, cat, reg), ()):
            if it == anchor:
                seeds_dict[it] += w
            else:
                seeds_dict[it] = w
        all_seeds.append(list(seeds_dict.items()))

    return all_items, all_scores, all_seeds
