"""Windowed item and group freshness/conversion stats strictly <= cutoff."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ..data import CACHE, DAY, GROUP, HOUR, MESSAGE, ROOT, TIME, fingerprint


def split_cache_dir(split_dir: Path) -> Path:
    manifest = json.loads((split_dir / "manifest.json").read_text())
    split_name = manifest["signature"]["split"]
    cache_dir = ROOT / "artifacts/cache" / split_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _manifest_sig(split_dir: Path, extra: dict | None = None) -> dict:
    manifest = json.loads((split_dir / "manifest.json").read_text())
    sig = {
        "split_signature": manifest["signature"],
        "cutoff_us": manifest["cutoff_us"],
    }
    if extra:
        sig.update(extra)
    return sig


def scan_history_asof(cutoff_us: int, lookback_days: int | None = None) -> pl.LazyFrame:
    """Scan deduplicated shards strictly <= cutoff_us (and >= cutoff - lookback_days)."""
    shards = sorted((CACHE / "shards").glob("shard=*"))
    if shards:
        lf = pl.scan_parquet([str(p / "*.parquet") for p in shards])
    else:
        from ..data import raw
        lf = pl.scan_parquet(raw("history")).with_columns(
            pl.col("event_type").cast(pl.Enum(["view", "favorite", MESSAGE]))
        )
    if lookback_days is not None:
        min_t = cutoff_us - lookback_days * DAY
        lf = lf.filter((pl.col(TIME) <= cutoff_us) & (pl.col(TIME) >= min_t))
    else:
        lf = lf.filter(pl.col(TIME) <= cutoff_us)
    return lf


def build_or_load_item_stats(
    split_dir: Path,
    *,
    force: bool = False,
) -> pl.DataFrame:
    """Build or load windowed per-item stats for all catalog items in split_dir."""
    cache_dir = split_cache_dir(split_dir)
    out_path = cache_dir / "item_stats.parquet"
    meta_path = cache_dir / "item_stats.meta.json"

    sig = _manifest_sig(
        split_dir,
        {"builder": fingerprint(Path(__file__)), "version": 2},
    )
    if not force and out_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == sig:
            return pl.read_parquet(out_path)

    t0 = time.perf_counter()
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])

    catalog = (
        pl.scan_parquet(split_dir / "catalog/*.parquet")
        .drop_nulls(GROUP)
        .select("item_id", *GROUP, "location_id", "events", "views", "last_seen")
    )

    # Scan history in [cutoff - 14d, cutoff] shard by shard or all shards for requested groups/all catalog
    # Process shard by shard to keep peak memory very low (<1 GB).
    shards = sorted((CACHE / "shards").glob("shard=*"))
    cat_parts = sorted((split_dir / "catalog").glob("*.parquet"), key=lambda p: int(p.stem))
    if len(shards) == len(cat_parts) and shards:
        parts_stats = []
        t6h = cutoff - 6 * HOUR
        t24h = cutoff - 24 * HOUR
        t72h = cutoff - 72 * HOUR
        t7d = cutoff - 7 * DAY
        t14d = cutoff - 14 * DAY

        for shard_dir, cat_file in zip(shards, cat_parts):
            cat_s = pl.scan_parquet(cat_file).drop_nulls(GROUP).select(
                "item_id", *GROUP, "location_id", "events", "views", "last_seen"
            )
            ev = (
                pl.scan_parquet(shard_dir / "*.parquet")
                .filter(pl.col(TIME) <= cutoff)
                .select("user_id", "item_id", "event_type", TIME)
            )
            # Compute first_seen across full <= cutoff, and windowed counts over 14d
            first_seen_df = ev.group_by("item_id").agg(
                pl.col(TIME).min().alias("first_seen"),
                pl.col("user_id").n_unique().alias("uniq_users_all"),
                (pl.col("event_type") == "favorite").sum().alias("favs_all"),
                (pl.col("event_type") == MESSAGE).sum().alias("msgs_all"),
            )
            ev14 = ev.filter(pl.col(TIME) >= t14d).unique(
                subset=["user_id", "item_id", "event_type", TIME]
            )
            win_df = ev14.group_by("item_id").agg(
                ((pl.col("event_type") == "view") & (pl.col(TIME) >= t6h)).sum().alias("views_6h"),
                ((pl.col("event_type") == "view") & (pl.col(TIME) >= t24h)).sum().alias("views_24h"),
                ((pl.col("event_type") == "view") & (pl.col(TIME) >= t72h)).sum().alias("views_72h"),
                ((pl.col("event_type") == "view") & (pl.col(TIME) >= t7d)).sum().alias("views_7d"),
                (pl.col("event_type") == "view").sum().alias("views_14d"),
                ((pl.col("event_type") == "favorite") & (pl.col(TIME) >= t24h)).sum().alias("favs_24h"),
                ((pl.col("event_type") == "favorite") & (pl.col(TIME) >= t72h)).sum().alias("favs_72h"),
                ((pl.col("event_type") == "favorite") & (pl.col(TIME) >= t7d)).sum().alias("favs_7d"),
                (pl.col("event_type") == "favorite").sum().alias("favs_14d"),
                ((pl.col("event_type") == MESSAGE) & (pl.col(TIME) >= t24h)).sum().alias("msgs_24h"),
                ((pl.col("event_type") == MESSAGE) & (pl.col(TIME) >= t72h)).sum().alias("msgs_72h"),
                ((pl.col("event_type") == MESSAGE) & (pl.col(TIME) >= t7d)).sum().alias("msgs_7d"),
                (pl.col("event_type") == MESSAGE).sum().alias("msgs_14d"),
                pl.col("user_id").filter(pl.col(TIME) >= t24h).n_unique().alias("uniq_users_24h"),
                pl.col("user_id").filter(pl.col(TIME) >= t7d).n_unique().alias("uniq_users_7d"),
                pl.col("user_id").n_unique().alias("uniq_users_14d"),
            )
            joined = (
                cat_s.join(first_seen_df, on="item_id", how="left")
                .join(win_df, on="item_id", how="left")
                .collect(engine="streaming")
            )
            parts_stats.append(joined)
        stats = pl.concat(parts_stats)
    else:
        raise RuntimeError("Expected matching shards and catalog parts")

    zero_cols = [
        "views_6h", "views_24h", "views_72h", "views_7d", "views_14d",
        "favs_24h", "favs_72h", "favs_7d", "favs_14d",
        "msgs_24h", "msgs_72h", "msgs_7d", "msgs_14d",
        "uniq_users_24h", "uniq_users_7d", "uniq_users_14d",
        "uniq_users_all", "favs_all", "msgs_all",
    ]
    stats = (
        stats.with_columns([pl.col(c).fill_null(0).cast(pl.Int32) for c in zero_cols])
        .with_columns(
            pl.col("first_seen").fill_null(pl.col("last_seen")),
            recency_hours=((cutoff - pl.col("last_seen")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0),
            age_hours=((cutoff - pl.col("first_seen")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0),
        )
        .with_columns(
            conv_rate=((pl.col("msgs_14d") + 0.3) / (pl.col("views_14d") + 20.0)).cast(pl.Float32),
            fav_rate=((pl.col("favs_14d") + 0.5) / (pl.col("views_14d") + 15.0)).cast(pl.Float32),
            # Freshness-weighted popularity score combining recency, views, favs, msgs
            fresh_score=(
                (
                    1.0 * pl.col("views_6h")
                    + 0.7 * pl.col("views_24h")
                    + 0.35 * pl.col("views_72h")
                    + 0.15 * pl.col("views_7d")
                    + 0.05 * pl.col("views_14d")
                    + 3.0 * pl.col("favs_24h")
                    + 1.5 * pl.col("favs_7d")
                    + 4.0 * pl.col("msgs_24h")
                    + 2.0 * pl.col("msgs_7d")
                ).log1p()
                * (-pl.col("recency_hours") / 48.0).exp()
                * (1.0 + 3.0 * ((pl.col("msgs_14d") + 0.3) / (pl.col("views_14d") + 20.0)))
            ).cast(pl.Float32),
        )
    )
    if stats["views_14d"].sum() <= 0 or (stats["views_14d"] > 0).mean() <= 0.3:
        raise RuntimeError(
            f"Sanity check failed in build_or_load_item_stats: "
            f"views_14d sum={stats['views_14d'].sum()}, nonzero_share={(stats['views_14d'] > 0).mean():.3f}"
        )
    stats.write_parquet(out_path)
    meta_path.write_text(json.dumps(sig))
    print(f"[item_stats] built {stats.height} items in {time.perf_counter() - t0:.2f}s", flush=True)
    return stats


def retrieve_fresh_pop(
    req: pl.DataFrame,
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    top_k: int = 100,
    loc_boost: float = 1.5,
) -> tuple[list[list[int]], list[list[float]]]:
    """Retrieve top-K fresh/conversion-weighted popular items per request.

    Combines top items in (microcat_id, region_id, location_id) with top items in
    (microcat_id, region_id) fallback, applying a location-match multiplier.
    """
    max_ban = max((len(v) for v in blocked.values()), default=0)
    pool_limit = top_k + 1 + max_ban

    # Restrict item_stats to groups present in req
    req_groups = req.select(GROUP).unique()
    cat_g = (
        item_stats.join(req_groups, on=GROUP, how="semi")
        .select("item_id", *GROUP, "location_id", "fresh_score")
    )

    # Top items per (microcat_id, region_id)
    grp_top = (
        cat_g.sort(["fresh_score", "item_id"], descending=[True, False])
        .group_by(GROUP)
        .agg(
            pl.col("item_id").head(pool_limit).alias("items"),
            pl.col("fresh_score").head(pool_limit).alias("scores"),
            pl.col("location_id").head(pool_limit).alias("locs"),
        )
    )
    grp_map: dict[tuple[int, int], tuple[list[int], list[float], list[int]]] = {
        (c, r): (items, scores, locs) for c, r, items, scores, locs in grp_top.iter_rows()
    }

    # Top items per (microcat_id, region_id, location_id)
    req_locs = (
        req.select("anchor_item_id")
        .unique()
        .join(cat_g.select(pl.col("item_id").alias("anchor_item_id"), "location_id"), on="anchor_item_id")
    )
    anc_loc_map = dict(req_locs.iter_rows())

    req_grp_locs = (
        req.select(*GROUP, "anchor_item_id")
        .with_columns(pl.col("anchor_item_id").replace_strict(anc_loc_map, default=None).alias("location_id"))
        .drop_nulls("location_id")
        .select(*GROUP, "location_id")
        .unique()
    )
    loc_top = (
        cat_g.join(req_grp_locs, on=[*GROUP, "location_id"], how="semi")
        .sort(["fresh_score", "item_id"], descending=[True, False])
        .group_by([*GROUP, "location_id"])
        .agg(
            pl.col("item_id").head(top_k + 20).alias("items"),
            pl.col("fresh_score").head(top_k + 20).alias("scores"),
        )
    )
    loc_map: dict[tuple[int, int, int], tuple[list[int], list[float]]] = {
        (c, r, loc): (items, scores) for c, r, loc, items, scores in loc_top.iter_rows()
    }

    all_items: list[list[int]] = []
    all_scores: list[list[float]] = []

    for user, anchor, cat, region in req.select("user_id", "anchor_item_id", *GROUP).iter_rows():
        excl = blocked.get(user, set()) | {anchor}
        anc_loc = anc_loc_map.get(anchor)
        cand_scores: dict[int, float] = {}

        if anc_loc is not None:
            l_entry = loc_map.get((cat, region, anc_loc))
            if l_entry is not None:
                for it, sc in zip(*l_entry):
                    if it not in excl:
                        cand_scores[it] = sc * loc_boost

        g_entry = grp_map.get((cat, region))
        if g_entry is not None:
            for it, sc, loc in zip(*g_entry):
                if it in excl:
                    continue
                if it not in cand_scores:
                    mult = loc_boost if (anc_loc is not None and loc == anc_loc) else 1.0
                    cand_scores[it] = sc * mult

        if cand_scores:
            ranked = sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            all_items.append([k for k, _ in ranked])
            all_scores.append([float(v) for _, v in ranked])
        else:
            all_items.append([])
            all_scores.append([])

    return all_items, all_scores
