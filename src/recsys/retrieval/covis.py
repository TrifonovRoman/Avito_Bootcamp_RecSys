"""Multi-edge time-decayed co-visitation and asymmetric view-to-message graph."""

from __future__ import annotations

import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from ..data import DAY, GROUP, HOUR, MESSAGE, TIME, fingerprint
from .stats import scan_history_asof, split_cache_dir


def _build_covis_tables(
    split_dir: Path,
    req_groups: pl.DataFrame,
    *,
    lookback_days: int = 14,
    max_events_per_user_group: int = 30,
    top_n_neighbors: int = 100,
    force: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build or load cached (covis_short, covis_24h, covis_to_msg) edge tables."""
    cache_dir = split_cache_dir(split_dir)
    p_short = cache_dir / "covis_short.parquet"
    p_24h = cache_dir / "covis_24h.parquet"
    p_msg = cache_dir / "covis_to_msg.parquet"
    meta_path = cache_dir / "covis.meta.json"

    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])
    sig = {
        "split_signature": manifest["signature"],
        "cutoff_us": cutoff,
        "lookback_days": lookback_days,
        "max_events": max_events_per_user_group,
        "top_n": top_n_neighbors,
        "n_groups": req_groups.height,
        "builder": fingerprint(Path(__file__)),
        "version": 3,
    }
    if not force and p_short.exists() and p_24h.exists() and p_msg.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == sig:
            return pl.read_parquet(p_short), pl.read_parquet(p_24h), pl.read_parquet(p_msg)

    t0 = time.perf_counter()
    catalog_req = (
        pl.scan_parquet(split_dir / "catalog/*.parquet")
        .drop_nulls(GROUP)
        .join(req_groups.lazy(), on=GROUP, how="semi")
        .select("item_id", *GROUP)
    )

    ev = (
        scan_history_asof(cutoff, lookback_days=lookback_days)
        .select("user_id", "item_id", "event_type", TIME)
        .join(catalog_req, on="item_id", how="inner")
        # Keep latest interaction per (user, item, event_type) without a full 50M-row global sort
        .group_by(["user_id", "item_id", "event_type", *GROUP])
        .agg(pl.col(TIME).max())
        .collect(engine="streaming")
    )

    # Compute item interaction degrees (popularity normalization)
    item_deg = (
        ev.group_by("item_id")
        .agg(pl.len().alias("deg"))
        .with_columns(pl.col("deg").cast(pl.Float32))
    )

    # Assign event weights and age decay, keep top M most recent events per (user, group)
    ev = (
        ev.with_columns(
            age_days=((cutoff - pl.col(TIME)).cast(pl.Float64) / DAY).clip(lower_bound=0.0),
            ev_w=pl.when(pl.col("event_type") == MESSAGE)
            .then(3.0)
            .when(pl.col("event_type") == "favorite")
            .then(1.8)
            .otherwise(1.0),
            is_msg=(pl.col("event_type") == MESSAGE),
            is_fav=(pl.col("event_type") == "favorite"),
        )
        .with_columns(
            decay_w=pl.col("ev_w") * (-pl.col("age_days") / 5.0).exp()
        )
        .sort(["user_id", *GROUP, TIME], descending=[False, False, False, True])
        .group_by(["user_id", *GROUP], maintain_order=False)
        .head(max_events_per_user_group)
    )

    # Filter to (user, group) sessions with 2 <= n_uniq and ug_len <= 50 (suppresses power-user noise & memory)
    ug_counts = ev.group_by(["user_id", *GROUP]).agg(
        pl.len().alias("ug_len"),
        pl.col("item_id").n_unique().alias("ug_nuniq"),
    ).filter((pl.col("ug_nuniq") >= 2) & (pl.col("ug_len") <= 50))

    ev = (
        ev.join(ug_counts.select("user_id", *GROUP, "ug_len"), on=["user_id", *GROUP], how="inner")
        # Swing-like inverse session-size normalization
        .with_columns(ug_norm=(1.0 / (pl.col("ug_len").cast(pl.Float64) + 1.0)).cast(pl.Float32))
    )

    # Process in 32 user hash buckets to bound peak memory on 16 GiB RAM (<4 GB)
    short_parts = []
    w24_parts = []
    msg_parts = []

    ev = ev.with_columns((pl.col("user_id").abs() % 32).alias("_bucket"))
    for b in range(32):
        sub = ev.filter(pl.col("_bucket") == b).select(
            "user_id", *GROUP, "item_id", TIME, "decay_w", "is_msg", "is_fav", "ug_norm"
        )
        if sub.height == 0:
            continue
        pairs = (
            sub.join(sub, on=["user_id", *GROUP], suffix="_r")
            .filter(pl.col("item_id") != pl.col("item_id_r"))
            .with_columns(dt=(pl.col(TIME + "_r") - pl.col(TIME)))
            .filter(pl.col("dt").abs() <= DAY)
            .with_columns(
                abs_dt=pl.col("dt").abs().cast(pl.Float64),
                base_w=(pl.col("decay_w") * pl.col("decay_w_r") * pl.col("ug_norm")).cast(pl.Float32),
            )
        )
        if pairs.height == 0:
            continue

        # 1) covis_short (|dt| <= 1h)
        p_s = (
            pairs.filter(pl.col("abs_dt") <= HOUR)
            .with_columns(w=(pl.col("base_w") * (-pl.col("abs_dt") / (0.5 * HOUR)).exp()).cast(pl.Float32))
            .group_by("item_id", "item_id_r")
            .agg(pl.col("w").sum())
        )
        if p_s.height:
            short_parts.append(p_s)

        # 2) covis_24h (|dt| <= 24h)
        p_24 = (
            pairs.with_columns(w=(pl.col("base_w") * (-pl.col("abs_dt") / (6.0 * HOUR)).exp()).cast(pl.Float32))
            .group_by("item_id", "item_id_r")
            .agg(pl.col("w").sum())
        )
        if p_24.height:
            w24_parts.append(p_24)

        # 3) covis_to_msg (target item_id_r is message or favorite, and occurred >= 0 or within 24h)
        p_m = (
            pairs.filter((pl.col("is_msg_r") | pl.col("is_fav_r")) & (pl.col("dt") >= -HOUR))
            .with_columns(
                action_mult=pl.when(pl.col("is_msg_r")).then(3.0).otherwise(1.0),
                dir_decay=(-pl.col("abs_dt") / (6.0 * HOUR)).exp(),
            )
            .with_columns(w=(pl.col("base_w") * pl.col("action_mult") * pl.col("dir_decay")).cast(pl.Float32))
            .group_by("item_id", "item_id_r")
            .agg(pl.col("w").sum())
        )
        if p_m.height:
            msg_parts.append(p_m)

    del ev
    gc.collect()

    def _finalize(parts: list[pl.DataFrame]) -> pl.DataFrame:
        if not parts:
            return pl.DataFrame(schema={"src": pl.Int32, "dst": pl.Int32, "w": pl.Float32})
        df = (
            pl.concat(parts)
            .group_by("item_id", "item_id_r")
            .agg(pl.col("w").sum())
            .join(item_deg.rename({"item_id": "item_id", "deg": "deg_src"}), on="item_id", how="left")
            .join(item_deg.rename({"item_id": "item_id_r", "deg": "deg_dst"}), on="item_id_r", how="left")
            .with_columns(
                w=(
                    pl.col("w")
                    / ((pl.col("deg_src").fill_null(1.0) * pl.col("deg_dst").fill_null(1.0)).sqrt() + 2.0)
                ).cast(pl.Float32)
            )
            .rename({"item_id": "src", "item_id_r": "dst"})
            .select("src", "dst", "w")
            .sort(["src", "w", "dst"], descending=[False, True, False])
            .group_by("src", maintain_order=True)
            .head(top_n_neighbors)
        )
        return df

    covis_short = _finalize(short_parts)
    covis_24h = _finalize(w24_parts)
    covis_msg = _finalize(msg_parts)

    covis_short.write_parquet(p_short)
    covis_24h.write_parquet(p_24h)
    covis_msg.write_parquet(p_msg)
    meta_path.write_text(json.dumps(sig))

    print(
        f"[covis] built short={covis_short.height}, 24h={covis_24h.height}, msg={covis_msg.height} "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return covis_short, covis_24h, covis_msg


def build_or_load_covis(
    split_dir: Path,
    req: pl.DataFrame,
    *,
    force: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    req_groups = req.select(GROUP).unique()
    return _build_covis_tables(split_dir, req_groups, force=force)


def _to_adj(df: pl.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if df.height == 0:
        return {}
    agg = df.group_by("src", maintain_order=False).agg(
        pl.col("dst").alias("dsts"),
        pl.col("w").alias("ws"),
    )
    adj: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for src, dsts, ws in agg.iter_rows():
        adj[int(src)] = (np.asarray(dsts, dtype=np.int32), np.asarray(ws, dtype=np.float32))
    return adj


def retrieve_covis(
    split_dir: Path,
    req: pl.DataFrame,
    seeds_per_req: list[list[tuple[int, float]]],
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    top_k: int = 120,
    w_short: float = 1.0,
    w_24h: float = 0.6,
    w_msg: float = 1.4,
    loc_boost: float = 1.25,
) -> tuple[
    list[list[int]],
    list[list[float]],
    list[dict[int, tuple[float, float, float]]],
]:
    """Retrieve candidates using multi-edge co-visitation from user+anchor seeds.

    Also returns per-request dict {item_id: (score_short, score_24h, score_msg)}
    for downstream feature engineering or multi-source blending.
    """
    covis_short, covis_24h, covis_msg = build_or_load_covis(split_dir, req)

    # Restrict adjacency dictionaries to seeds actually appearing in requests!
    all_seed_ids = pl.DataFrame(
        {"src": list({it for seeds in seeds_per_req for it, _ in seeds})},
        schema={"src": pl.Int32},
    )
    adj_s = _to_adj(covis_short.join(all_seed_ids, on="src", how="semi"))
    adj_24 = _to_adj(covis_24h.join(all_seed_ids, on="src", how="semi"))
    adj_m = _to_adj(covis_msg.join(all_seed_ids, on="src", how="semi"))

    # Map item -> (microcat, region, location, recency_hours) for fast eligibility + loc match
    req_groups = req.select(GROUP).unique()
    cat_sub = item_stats.join(req_groups, on=GROUP, how="semi").select(
        "item_id", *GROUP, "location_id", "recency_hours"
    )
    item_info: dict[int, tuple[int, int, int, float]] = {
        int(it): (int(c), int(r), int(loc), float(rec))
        for it, c, r, loc, rec in cat_sub.iter_rows()
    }

    all_items: list[list[int]] = []
    all_scores: list[list[float]] = []
    all_components: list[dict[int, tuple[float, float, float]]] = []

    for (user, anchor, cat, reg), seeds in zip(
        req.select("user_id", "anchor_item_id", *GROUP).iter_rows(),
        seeds_per_req,
    ):
        excl = blocked.get(user, set()) | {anchor}
        anc_info = item_info.get(anchor)
        anc_loc = anc_info[2] if anc_info is not None else None

        sc_s: dict[int, float] = defaultdict(float)
        sc_24: dict[int, float] = defaultdict(float)
        sc_m: dict[int, float] = defaultdict(float)

        for seed_id, sw in seeds:
            if seed_id in adj_s:
                dsts, ws = adj_s[seed_id]
                for d, w in zip(dsts.tolist(), ws.tolist()):
                    sc_s[d] += sw * w
            if seed_id in adj_24:
                dsts, ws = adj_24[seed_id]
                for d, w in zip(dsts.tolist(), ws.tolist()):
                    sc_24[d] += sw * w
            if seed_id in adj_m:
                dsts, ws = adj_m[seed_id]
                for d, w in zip(dsts.tolist(), ws.tolist()):
                    sc_m[d] += sw * w

        cands = set(sc_s) | set(sc_24) | set(sc_m)
        scored: list[tuple[float, int]] = []
        comp: dict[int, tuple[float, float, float]] = {}

        for d in cands:
            if d in excl:
                continue
            info = item_info.get(d)
            if info is None or info[0] != cat or info[1] != reg:
                continue
            vs = sc_s.get(d, 0.0)
            v24 = sc_24.get(d, 0.0)
            vm = sc_m.get(d, 0.0)
            mult = loc_boost if (anc_loc is not None and info[2] == anc_loc) else 1.0
            fresh_mult = 0.8 + 0.2 * float(np.exp(-info[3] / 72.0))
            tot = (w_short * vs + w_24h * v24 + w_msg * vm) * mult * fresh_mult
            scored.append((tot, d))
            comp[d] = (vs, v24, vm)

        scored.sort(key=lambda x: (-x[0], x[1]))
        top_scored = scored[:top_k]
        all_items.append([d for _, d in top_scored])
        all_scores.append([float(s) for s, _ in top_scored])
        all_components.append({d: comp[d] for _, d in top_scored})

    return all_items, all_scores, all_components


def retrieve_covis_detailed(
    split_dir: Path,
    req: pl.DataFrame,
    seeds_per_req: list[list[tuple[int, float]]],
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    top_k: int = 120,
    w_short: float = 1.0,
    w_24h: float = 0.6,
    w_msg: float = 1.4,
    loc_boost: float = 1.25,
) -> tuple[
    list[list[int]],
    list[list[float]],
    list[dict[int, tuple[float, float, float, float, float]]],
]:
    """Retrieve co-visitation candidates AND return 5-component scores per candidate:
    (score_short, score_24h, score_msg, anchor_only_covis, total_covis).
    """
    covis_short, covis_24h, covis_msg = build_or_load_covis(split_dir, req)

    all_seed_ids = pl.DataFrame(
        {"src": list({it for seeds in seeds_per_req for it, _ in seeds} | set(req["anchor_item_id"].to_list()))},
        schema={"src": pl.Int32},
    )
    adj_s = _to_adj(covis_short.join(all_seed_ids, on="src", how="semi"))
    adj_24 = _to_adj(covis_24h.join(all_seed_ids, on="src", how="semi"))
    adj_m = _to_adj(covis_msg.join(all_seed_ids, on="src", how="semi"))

    req_groups = req.select(GROUP).unique()
    cat_sub = item_stats.join(req_groups, on=GROUP, how="semi").select(
        "item_id", *GROUP, "location_id", "recency_hours"
    )
    item_info: dict[int, tuple[int, int, int, float]] = {
        int(it): (int(c), int(r), int(loc), float(rec))
        for it, c, r, loc, rec in cat_sub.iter_rows()
    }

    all_items: list[list[int]] = []
    all_scores: list[list[float]] = []
    all_components: list[dict[int, tuple[float, float, float, float, float]]] = []

    for (user, anchor, cat, reg), seeds in zip(
        req.select("user_id", "anchor_item_id", *GROUP).iter_rows(),
        seeds_per_req,
    ):
        excl = blocked.get(user, set()) | {anchor}
        anc_info = item_info.get(anchor)
        anc_loc = anc_info[2] if anc_info is not None else None

        sc_s: dict[int, float] = defaultdict(float)
        sc_24: dict[int, float] = defaultdict(float)
        sc_m: dict[int, float] = defaultdict(float)
        sc_anc: dict[int, float] = defaultdict(float)

        if anchor in adj_s:
            for d, w in zip(*adj_s[anchor]):
                sc_anc[int(d)] += w_short * float(w)
        if anchor in adj_24:
            for d, w in zip(*adj_24[anchor]):
                sc_anc[int(d)] += w_24h * float(w)
        if anchor in adj_m:
            for d, w in zip(*adj_m[anchor]):
                sc_anc[int(d)] += w_msg * float(w)

        for seed_id, sw in seeds:
            if seed_id in adj_s:
                dsts, ws = adj_s[seed_id]
                for d, w in zip(dsts.tolist(), ws.tolist()):
                    sc_s[d] += sw * w
            if seed_id in adj_24:
                dsts, ws = adj_24[seed_id]
                for d, w in zip(dsts.tolist(), ws.tolist()):
                    sc_24[d] += sw * w
            if seed_id in adj_m:
                dsts, ws = adj_m[seed_id]
                for d, w in zip(dsts.tolist(), ws.tolist()):
                    sc_m[d] += sw * w

        cands = set(sc_s) | set(sc_24) | set(sc_m)
        scored: list[tuple[float, int]] = []
        comp: dict[int, tuple[float, float, float, float, float]] = {}

        for d in cands:
            if d in excl:
                continue
            info = item_info.get(d)
            if info is None or info[0] != cat or info[1] != reg:
                continue
            vs = sc_s.get(d, 0.0)
            v24 = sc_24.get(d, 0.0)
            vm = sc_m.get(d, 0.0)
            va = sc_anc.get(d, 0.0)
            mult = loc_boost if (anc_loc is not None and info[2] == anc_loc) else 1.0
            fresh_mult = 0.8 + 0.2 * float(np.exp(-info[3] / 72.0))
            tot = (w_short * vs + w_24h * v24 + w_msg * vm) * mult * fresh_mult
            scored.append((tot, d))
            comp[d] = (vs, v24, vm, va, tot)

        scored.sort(key=lambda x: (-x[0], x[1]))
        top_scored = scored[:top_k]
        all_items.append([d for _, d in top_scored])
        all_scores.append([float(s) for s, _ in top_scored])
        all_components.append({d: comp[d] for _, d in top_scored})

    return all_items, all_scores, all_components
