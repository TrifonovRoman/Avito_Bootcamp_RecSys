"""Unified Stage-1 candidate generation and ~95-feature extraction for Learning-to-Rank."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from ..data import GROUP, HOUR, MESSAGE, PAIR, TIME
from ..retrieval import (
    build_or_load_item_stats,
    retrieve_covis_detailed,
    retrieve_fresh_pop,
    retrieve_global_embeddings,
    retrieve_graph_cf_all,
    retrieve_personal_and_seeds,
)

# Feature weights for candidate selection (RRF v2)
_RRF_WEIGHTS = {
    "pers": 3.6,
    "cov": 1.3,
    "rp3": 0.9,
    "rp3_msg": 0.9,
    "rp3_multi": 0.5,
    "rp3_anc": 0.5,
    "ease": 0.7,
    "emb": 0.8,
    "pop": 0.35,
}
_RRF_K = 15.0


def _list_to_score_rank(items: list[int], scores: list[float]) -> dict[int, tuple[float, int]]:
    return {int(it): (float(sc), rank) for rank, (it, sc) in enumerate(zip(items, scores))}


def build_ltr_features(
    split_dir: Path,
    out_path: Path,
    *,
    max_cands: int = 180,
    include_labels: bool = False,
    expanded_pool: bool = False,
) -> Path:
    """Build Stage-1 candidate pool and ~95 float32 features per (request_id, item_id).

    NEVER reads targets.parquet when include_labels=False.
    """
    t0 = time.perf_counter()
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])

    req = pl.read_parquet(split_dir / "requests.parquet")
    blocked: dict[int, set[int]] = defaultdict(set)
    for u, it in pl.read_parquet(split_dir / "blocked.parquet").iter_rows():
        blocked[int(u)].add(int(it))

    item_stats = build_or_load_item_stats(split_dir)

    k_pop = 80 if expanded_pool else 60
    k_pers = 80 if expanded_pool else 60
    k_cov = 120 if expanded_pool else 80
    k_gcf = 120 if expanded_pool else 80
    k_emb = 100 if expanded_pool else 70

    # Run all Stage-1 retrievers once
    pop_its, pop_scs = retrieve_fresh_pop(req, item_stats, blocked, top_k=k_pop, loc_boost=1.5)
    pers_its, pers_scs, seeds = retrieve_personal_and_seeds(
        split_dir, req, item_stats, blocked, top_k=k_pers
    )
    cov_its, cov_scs, cov_comp = retrieve_covis_detailed(
        split_dir, req, seeds, item_stats, blocked, top_k=k_cov
    )
    gcf = retrieve_graph_cf_all(
        split_dir,
        req,
        seeds,
        item_stats,
        blocked,
        top_k=k_gcf,
        run_rp3=True,
        run_rp3_msg=True,
        run_rp3_multihop=True,
        run_rp3_anchor=True,
        run_ease=True,
    )
    emb_its, emb_scs, emb_f32, item_to_row, (q_anc, q_grp, q_glob) = (
        retrieve_global_embeddings(split_dir, req, item_stats, blocked, top_k=k_emb)
    )
    if expanded_pool:
        from .features_v2 import retrieve_i2v_candidates
        i2v_its, i2v_scs = retrieve_i2v_candidates(split_dir, req, item_stats, blocked, top_k=100)
    else:
        i2v_its = [[] for _ in range(req.height)]
        i2v_scs = [[] for _ in range(req.height)]

    rp3_its, rp3_scs = gcf["rp3"]
    rp3_msg_its, rp3_msg_scs = gcf["rp3_msg"]
    rp3_multi_its, rp3_multi_scs = gcf["rp3_multihop"]
    rp3_anc_its, rp3_anc_scs = gcf["rp3_anchor"]
    ease_its, ease_scs = gcf["ease"]

    t_ret = time.perf_counter()
    print(f"[features] retrievers finished in {t_ret - t0:.2f}s, assembling candidates...", flush=True)

    # Assemble candidate pool & retrieval-source features row by row
    req_ids = req["request_id"].to_list()
    req_users = req["user_id"].to_list()
    req_anchors = req["anchor_item_id"].to_list()
    req_anc_ts = req["anchor_view_offset_us"].to_list()
    req_cats = req["microcat_id"].to_list()
    req_regs = req["region_id"].to_list()
    n_req = len(req_ids)

    # Preallocate Python lists for flat candidate columns (fast & compact)
    c_req_idx: list[int] = []
    c_item: list[int] = []

    # 29 retrieval + embedding features
    f_pers_sc: list[float] = []
    f_pers_ir: list[float] = []
    f_cov_sc: list[float] = []
    f_cov_ir: list[float] = []
    f_cov_short: list[float] = []
    f_cov_24h: list[float] = []
    f_cov_msg: list[float] = []
    f_cov_anc: list[float] = []
    f_rp3_sc: list[float] = []
    f_rp3_ir: list[float] = []
    f_rp3m_sc: list[float] = []
    f_rp3m_ir: list[float] = []
    f_rp3mu_sc: list[float] = []
    f_rp3mu_ir: list[float] = []
    f_rp3a_sc: list[float] = []
    f_rp3a_ir: list[float] = []
    f_ease_sc: list[float] = []
    f_ease_ir: list[float] = []
    f_emb_sc: list[float] = []
    f_emb_ir: list[float] = []
    f_pop_sc: list[float] = []
    f_pop_ir: list[float] = []
    f_n_hits: list[float] = []
    f_rrf_sc: list[float] = []
    f_rrf_ir: list[float] = []
    f_best_ir: list[float] = []

    for r_idx in range(n_req):
        user = int(req_users[r_idx])
        anchor = int(req_anchors[r_idx])
        excl = blocked.get(user, set()) | {anchor}

        m_pers = _list_to_score_rank(pers_its[r_idx], pers_scs[r_idx])
        m_cov = _list_to_score_rank(cov_its[r_idx], cov_scs[r_idx])
        m_rp3 = _list_to_score_rank(rp3_its[r_idx], rp3_scs[r_idx])
        m_rp3m = _list_to_score_rank(rp3_msg_its[r_idx], rp3_msg_scs[r_idx])
        m_rp3mu = _list_to_score_rank(rp3_multi_its[r_idx], rp3_multi_scs[r_idx])
        m_rp3a = _list_to_score_rank(rp3_anc_its[r_idx], rp3_anc_scs[r_idx])
        m_ease = _list_to_score_rank(ease_its[r_idx], ease_scs[r_idx])
        m_emb = _list_to_score_rank(emb_its[r_idx], emb_scs[r_idx])
        m_i2v = _list_to_score_rank(i2v_its[r_idx], i2v_scs[r_idx]) if expanded_pool else {}
        m_pop = _list_to_score_rank(pop_its[r_idx], pop_scs[r_idx])
        c_dict = cov_comp[r_idx]

        # Union of all sources
        union_its = (
            set(m_pers)
            | set(m_cov)
            | set(m_rp3)
            | set(m_rp3m)
            | set(m_rp3mu)
            | set(m_rp3a)
            | set(m_ease)
            | set(m_emb)
            | set(m_i2v)
            | set(m_pop)
        ) - excl

        if not union_its:
            continue

        # Score union by RRF_v2 and always retain all personal items (up to 60 if expanded) + top up to max_cands
        scored_union: list[tuple[float, int]] = []
        rrf_map: dict[int, float] = {}
        for it in union_its:
            rrf = 0.0
            for m, w in (
                (m_pers, _RRF_WEIGHTS["pers"]),
                (m_cov, _RRF_WEIGHTS["cov"]),
                (m_rp3, _RRF_WEIGHTS["rp3"]),
                (m_rp3m, _RRF_WEIGHTS["rp3_msg"]),
                (m_rp3mu, _RRF_WEIGHTS["rp3_multi"]),
                (m_rp3a, _RRF_WEIGHTS["rp3_anc"]),
                (m_ease, _RRF_WEIGHTS["ease"]),
                (m_emb, _RRF_WEIGHTS["emb"]),
                (m_i2v, 0.8),
                (m_pop, _RRF_WEIGHTS["pop"]),
            ):
                entry = m.get(it)
                if entry is not None:
                    rrf += w / (_RRF_K + entry[1] + 1.0)
            rrf_map[it] = rrf
            scored_union.append((rrf, it))

        scored_union.sort(key=lambda x: (-x[0], x[1]))
        # Keep personal items + top from scored_union up to max_cands
        pers_keep = 60 if expanded_pool else 50
        kept: list[int] = []
        kept_set: set[int] = set()
        for it in pers_its[r_idx][:pers_keep]:
            if it not in excl and it not in kept_set:
                kept.append(it)
                kept_set.add(it)
        for _, it in scored_union:
            if len(kept) >= max_cands:
                break
            if it not in kept_set:
                kept.append(it)
                kept_set.add(it)

        # Re-sort kept by rrf_map descending so rrf_rank is clean
        kept.sort(key=lambda it: (-rrf_map[it], it))

        for rrf_rank, it in enumerate(kept):
            c_req_idx.append(r_idx)
            c_item.append(it)

            hits = 0
            best_ir = 0.0

            def _extract(m: dict[int, tuple[float, int]]) -> tuple[float, float]:
                nonlocal hits, best_ir
                e = m.get(it)
                if e is None:
                    return 0.0, 0.0
                hits += 1
                ir = 1.0 / (e[1] + 1.0)
                if ir > best_ir:
                    best_ir = ir
                return e[0], ir

            sc, ir = _extract(m_pers)
            f_pers_sc.append(sc)
            f_pers_ir.append(ir)

            sc, ir = _extract(m_cov)
            f_cov_sc.append(sc)
            f_cov_ir.append(ir)
            cc = c_dict.get(it)
            if cc is not None:
                f_cov_short.append(cc[0])
                f_cov_24h.append(cc[1])
                f_cov_msg.append(cc[2])
                f_cov_anc.append(cc[3])
            else:
                f_cov_short.append(0.0)
                f_cov_24h.append(0.0)
                f_cov_msg.append(0.0)
                f_cov_anc.append(0.0)

            sc, ir = _extract(m_rp3)
            f_rp3_sc.append(sc)
            f_rp3_ir.append(ir)

            sc, ir = _extract(m_rp3m)
            f_rp3m_sc.append(sc)
            f_rp3m_ir.append(ir)

            sc, ir = _extract(m_rp3mu)
            f_rp3mu_sc.append(sc)
            f_rp3mu_ir.append(ir)

            sc, ir = _extract(m_rp3a)
            f_rp3a_sc.append(sc)
            f_rp3a_ir.append(ir)

            sc, ir = _extract(m_ease)
            f_ease_sc.append(sc)
            f_ease_ir.append(ir)

            sc, ir = _extract(m_emb)
            f_emb_sc.append(sc)
            f_emb_ir.append(ir)

            sc, ir = _extract(m_pop)
            f_pop_sc.append(sc)
            f_pop_ir.append(ir)

            f_n_hits.append(float(hits))
            f_rrf_sc.append(rrf_map[it])
            f_rrf_ir.append(1.0 / (rrf_rank + 1.0))
            f_best_ir.append(best_ir)

    # Free heavy retriever outputs before dense cosine + Polars joins
    del pop_its, pop_scs, pers_its, pers_scs, seeds, cov_its, cov_scs, cov_comp, gcf
    del rp3_its, rp3_scs, rp3_msg_its, rp3_msg_scs, rp3_multi_its, rp3_multi_scs
    del rp3_anc_its, rp3_anc_scs, ease_its, ease_scs, emb_its, emb_scs, i2v_its, i2v_scs
    gc.collect()

    n_rows = len(c_item)
    req_idx_np = np.asarray(c_req_idx, dtype=np.int32)
    cand_item_np = np.asarray(c_item, dtype=np.int32)

    # Vectorized exact dense cosine similarities for every candidate in the pool!
    cos_anc = np.zeros(n_rows, dtype=np.float32)
    cos_grp = np.zeros(n_rows, dtype=np.float32)
    cos_glob = np.zeros(n_rows, dtype=np.float32)
    in_emb = np.zeros(n_rows, dtype=np.float32)

    emb_rows = np.fromiter((item_to_row.get(int(it), -1) for it in cand_item_np), dtype=np.int32, count=n_rows)
    valid_mask = emb_rows >= 0
    if valid_mask.any():
        in_emb[valid_mask] = 1.0
        v_rows = emb_rows[valid_mask]
        v_reqs = req_idx_np[valid_mask]
        # Process in chunks to keep temporary arrays tiny
        chunk = 500_000
        v_idx = np.flatnonzero(valid_mask)
        for s in range(0, len(v_idx), chunk):
            e = min(s + chunk, len(v_idx))
            pos = v_idx[s:e]
            e_vecs = emb_f32[v_rows[s:e]]
            r_sub = v_reqs[s:e]
            cos_anc[pos] = np.einsum("ij,ij->i", e_vecs, q_anc[r_sub])
            cos_grp[pos] = np.einsum("ij,ij->i", e_vecs, q_grp[r_sub])
            cos_glob[pos] = np.einsum("ij,ij->i", e_vecs, q_glob[r_sub])

    del emb_f32, q_anc, q_grp, q_glob, item_to_row, emb_rows, valid_mask
    gc.collect()

    # Build base candidate DataFrame
    cand_df = pl.DataFrame(
        {
            "request_id": pl.Series([req_ids[i] for i in c_req_idx], dtype=pl.String),
            "user_id": pl.Series([req_users[i] for i in c_req_idx], dtype=pl.Int32),
            "anchor_item_id": pl.Series([req_anchors[i] for i in c_req_idx], dtype=pl.Int32),
            "anchor_view_offset_us": pl.Series([req_anc_ts[i] for i in c_req_idx], dtype=pl.Int64),
            "microcat_id": pl.Series([req_cats[i] for i in c_req_idx], dtype=pl.Int32),
            "region_id": pl.Series([req_regs[i] for i in c_req_idx], dtype=pl.Int32),
            "item_id": pl.Series(cand_item_np, dtype=pl.Int32),
            "pers_sc": pl.Series(f_pers_sc, dtype=pl.Float32),
            "pers_ir": pl.Series(f_pers_ir, dtype=pl.Float32),
            "cov_sc": pl.Series(f_cov_sc, dtype=pl.Float32),
            "cov_ir": pl.Series(f_cov_ir, dtype=pl.Float32),
            "cov_short": pl.Series(f_cov_short, dtype=pl.Float32),
            "cov_24h": pl.Series(f_cov_24h, dtype=pl.Float32),
            "cov_msg": pl.Series(f_cov_msg, dtype=pl.Float32),
            "cov_anc": pl.Series(f_cov_anc, dtype=pl.Float32),
            "rp3_sc": pl.Series(f_rp3_sc, dtype=pl.Float32),
            "rp3_ir": pl.Series(f_rp3_ir, dtype=pl.Float32),
            "rp3m_sc": pl.Series(f_rp3m_sc, dtype=pl.Float32),
            "rp3m_ir": pl.Series(f_rp3m_ir, dtype=pl.Float32),
            "rp3mu_sc": pl.Series(f_rp3mu_sc, dtype=pl.Float32),
            "rp3mu_ir": pl.Series(f_rp3mu_ir, dtype=pl.Float32),
            "rp3a_sc": pl.Series(f_rp3a_sc, dtype=pl.Float32),
            "rp3a_ir": pl.Series(f_rp3a_ir, dtype=pl.Float32),
            "ease_sc": pl.Series(f_ease_sc, dtype=pl.Float32),
            "ease_ir": pl.Series(f_ease_ir, dtype=pl.Float32),
            "emb_sc": pl.Series(f_emb_sc, dtype=pl.Float32),
            "emb_ir": pl.Series(f_emb_ir, dtype=pl.Float32),
            "pop_sc": pl.Series(f_pop_sc, dtype=pl.Float32),
            "pop_ir": pl.Series(f_pop_ir, dtype=pl.Float32),
            "n_hits": pl.Series(f_n_hits, dtype=pl.Float32),
            "rrf_sc": pl.Series(f_rrf_sc, dtype=pl.Float32),
            "rrf_ir": pl.Series(f_rrf_ir, dtype=pl.Float32),
            "best_ir": pl.Series(f_best_ir, dtype=pl.Float32),
            "cos_anc": pl.Series(cos_anc, dtype=pl.Float32),
            "cos_grp": pl.Series(cos_grp, dtype=pl.Float32),
            "cos_glob": pl.Series(cos_glob, dtype=pl.Float32),
            "in_emb": pl.Series(in_emb, dtype=pl.Float32),
        }
    )

    del c_req_idx, c_item, cos_anc, cos_grp, cos_glob, in_emb
    gc.collect()

    # Granular User-Item Personal History Features (~16 features)
    uh = pl.read_parquet(split_dir / "user_history.parquet").select(
        "user_id", "item_id", "event_type", TIME
    )
    uh_cat = uh.join(item_stats.select("item_id", *GROUP, "location_id"), on="item_id", how="inner")

    # Per (user, item) history stats
    t1h = cutoff - HOUR
    t6h = cutoff - 6 * HOUR
    t24h = cutoff - 24 * HOUR
    ui_hist = (
        uh.filter(pl.col("event_type") != MESSAGE)
        .group_by(PAIR)
        .agg(
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("ui_n_views"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("ui_n_favs"),
            pl.col(TIME).max().alias("ui_last_t"),
            pl.col(TIME).min().alias("ui_first_t"),
            pl.col(TIME).filter(pl.col("event_type") == "favorite").max().alias("ui_last_fav_t"),
            ((pl.col("event_type") == "view") & (pl.col(TIME) >= t1h)).sum().cast(pl.Float32).alias("ui_views_1h"),
            ((pl.col("event_type") == "view") & (pl.col(TIME) >= t6h)).sum().cast(pl.Float32).alias("ui_views_6h"),
            ((pl.col("event_type") == "view") & (pl.col(TIME) >= t24h)).sum().cast(pl.Float32).alias("ui_views_24h"),
        )
    )

    # User-level and User-Group-level context stats
    u_tot = uh.group_by("user_id").agg(pl.len().cast(pl.Float32).alias("u_total_events"))
    ug_stats = uh_cat.group_by(["user_id", *GROUP]).agg(
        (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("ug_views"),
        (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("ug_favs"),
        (pl.col("event_type") == MESSAGE).sum().cast(pl.Float32).alias("ug_msgs"),
        pl.col("item_id").n_unique().cast(pl.Float32).alias("ug_n_uniq"),
    )
    # User recency rank of each item inside (user, group)
    ui_grp_rank = (
        uh_cat.filter(pl.col("event_type") != MESSAGE)
        .group_by(["user_id", *GROUP, "item_id"])
        .agg(pl.col(TIME).max().alias("_max_t"))
        .with_columns(
            ui_rec_rank_grp=pl.col("_max_t")
            .rank(method="min", descending=True)
            .over(["user_id", *GROUP])
            .cast(pl.Float32)
        )
        .select("user_id", *GROUP, "item_id", "ui_rec_rank_grp")
    )
    # User location affinity (fraction of user's events in this location_id)
    u_loc_aff = (
        uh_cat.group_by(["user_id", "location_id"])
        .agg(pl.len().cast(pl.Float32).alias("_uloc_n"))
        .join(u_tot, on="user_id")
        .with_columns((pl.col("_uloc_n") / (pl.col("u_total_events") + 1.0)).alias("u_loc_aff"))
        .select("user_id", "location_id", "u_loc_aff")
    )

    # Group stats & Location share in group from item_stats
    req_groups = req.select(GROUP).unique()
    cat_g = item_stats.join(req_groups, on=GROUP, how="semi")
    grp_agg = cat_g.group_by(GROUP).agg(
        pl.len().cast(pl.Float32).log1p().alias("grp_n_items_log"),
        pl.col("conv_rate").mean().cast(pl.Float32).alias("grp_mean_conv"),
        pl.col("views_14d").sum().cast(pl.Float32).alias("_grp_v14"),
    )
    loc_share = (
        cat_g.group_by([*GROUP, "location_id"])
        .agg(pl.len().cast(pl.Float32).alias("_loc_n"))
        .join(cat_g.group_by(GROUP).agg(pl.len().cast(pl.Float32).alias("_grp_n")), on=GROUP)
        .with_columns((pl.col("_loc_n") / (pl.col("_grp_n") + 1.0)).alias("cand_loc_share"))
        .select(*GROUP, "location_id", "cand_loc_share")
    )

    # Item stats columns for candidate and anchor
    cand_st_cols = [
        "item_id", "location_id", "views", "views_6h", "views_24h", "views_72h", "views_7d", "views_14d",
        "favs_24h", "favs_7d", "favs_14d", "msgs_24h", "msgs_7d", "msgs_14d",
        "uniq_users_24h", "uniq_users_14d", "recency_hours", "age_hours",
        "conv_rate", "fav_rate", "fresh_score",
    ]
    anc_st = cat_g.select(
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("location_id").alias("anc_loc"),
        pl.col("views").cast(pl.Float32).alias("anc_views"),
        pl.col("recency_hours").cast(pl.Float32).alias("anc_rec_h"),
        pl.col("age_hours").cast(pl.Float32).alias("anc_age_h"),
        pl.col("conv_rate").cast(pl.Float32).alias("anc_conv"),
    )

    # Join all features cleanly in Polars
    feat_df = (
        cand_df.lazy()
        .join(cat_g.select(cand_st_cols).lazy(), on="item_id", how="left")
        .join(anc_st.lazy(), on="anchor_item_id", how="left")
        .join(ui_hist.lazy(), on=PAIR, how="left")
        .join(ui_grp_rank.lazy(), on=["user_id", *GROUP, "item_id"], how="left")
        .join(u_tot.lazy(), on="user_id", how="left")
        .join(ug_stats.lazy(), on=["user_id", *GROUP], how="left")
        .join(u_loc_aff.lazy(), on=["user_id", "location_id"], how="left")
        .join(grp_agg.lazy(), on=GROUP, how="left")
        .join(loc_share.lazy(), on=[*GROUP, "location_id"], how="left")
        .with_columns(
            # Personal history derived features
            is_seen=pl.col("ui_n_views").is_not_null().cast(pl.Float32),
            ui_n_views=pl.col("ui_n_views").fill_null(0.0),
            ui_n_favs=pl.col("ui_n_favs").fill_null(0.0),
            ui_views_1h=pl.col("ui_views_1h").fill_null(0.0),
            ui_views_6h=pl.col("ui_views_6h").fill_null(0.0),
            ui_views_24h=pl.col("ui_views_24h").fill_null(0.0),
            ui_rec_rank_grp=pl.col("ui_rec_rank_grp").fill_null(999.0),
            u_total_events=pl.col("u_total_events").fill_null(0.0),
            ug_views=pl.col("ug_views").fill_null(0.0),
            ug_favs=pl.col("ug_favs").fill_null(0.0),
            ug_msgs=pl.col("ug_msgs").fill_null(0.0),
            ug_n_uniq=pl.col("ug_n_uniq").fill_null(0.0),
            u_loc_aff=pl.col("u_loc_aff").fill_null(0.0),
            cand_loc_share=pl.col("cand_loc_share").fill_null(0.0),
        )
        .with_columns(
            is_repeat_view=(pl.col("ui_n_views") >= 2).cast(pl.Float32),
            fav_x_repeat=((pl.col("ui_n_favs") > 0) & (pl.col("ui_n_views") >= 2)).cast(pl.Float32),
            ui_hours_since_last=pl.when(pl.col("ui_last_t").is_not_null())
            .then(((cutoff - pl.col("ui_last_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .otherwise(9999.0)
            .cast(pl.Float32),
            ui_hours_since_first=pl.when(pl.col("ui_first_t").is_not_null())
            .then(((cutoff - pl.col("ui_first_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .otherwise(9999.0)
            .cast(pl.Float32),
            ui_hours_since_fav=pl.when(pl.col("ui_last_fav_t").is_not_null())
            .then(((cutoff - pl.col("ui_last_fav_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .otherwise(9999.0)
            .cast(pl.Float32),
            ui_view_span_h=pl.when(pl.col("ui_last_t").is_not_null())
            .then(((pl.col("ui_last_t") - pl.col("ui_first_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .otherwise(0.0)
            .cast(pl.Float32),
            dt_from_anchor_h=pl.when(pl.col("ui_last_t").is_not_null())
            .then((pl.col("ui_last_t") - pl.col("anchor_view_offset_us")).cast(pl.Float64) / HOUR)
            .otherwise(9999.0)
            .cast(pl.Float32),
            viewed_after_anchor=(
                pl.col("ui_last_t").is_not_null() & (pl.col("ui_last_t") > pl.col("anchor_view_offset_us"))
            ).cast(pl.Float32),
            share_ug_views=(pl.col("ui_n_views") / (pl.col("ug_views") + 1.0)).cast(pl.Float32),
            # Item velocity & derived stats
            views_log=pl.col("views").fill_null(0).cast(pl.Float32).log1p(),
            views_6h=pl.col("views_6h").fill_null(0).cast(pl.Float32),
            views_24h=pl.col("views_24h").fill_null(0).cast(pl.Float32),
            views_72h=pl.col("views_72h").fill_null(0).cast(pl.Float32),
            views_7d=pl.col("views_7d").fill_null(0).cast(pl.Float32),
            views_14d=pl.col("views_14d").fill_null(0).cast(pl.Float32),
            favs_24h=pl.col("favs_24h").fill_null(0).cast(pl.Float32),
            favs_7d=pl.col("favs_7d").fill_null(0).cast(pl.Float32),
            favs_14d=pl.col("favs_14d").fill_null(0).cast(pl.Float32),
            msgs_24h=pl.col("msgs_24h").fill_null(0).cast(pl.Float32),
            msgs_7d=pl.col("msgs_7d").fill_null(0).cast(pl.Float32),
            msgs_14d=pl.col("msgs_14d").fill_null(0).cast(pl.Float32),
            uniq_users_24h=pl.col("uniq_users_24h").fill_null(0).cast(pl.Float32),
            uniq_users_14d=pl.col("uniq_users_14d").fill_null(0).cast(pl.Float32),
            recency_hours=pl.col("recency_hours").fill_null(999.0).cast(pl.Float32),
            age_hours=pl.col("age_hours").fill_null(999.0).cast(pl.Float32),
            conv_rate=pl.col("conv_rate").fill_null(0.0).cast(pl.Float32),
            fav_rate=pl.col("fav_rate").fill_null(0.0).cast(pl.Float32),
            fresh_score=pl.col("fresh_score").fill_null(0.0).cast(pl.Float32),
            # Anchor-candidate & context diffs
            same_location=(pl.col("location_id") == pl.col("anc_loc")).fill_null(False).cast(pl.Float32),
            anchor_hours_ago=((cutoff - pl.col("anchor_view_offset_us")).cast(pl.Float64) / HOUR).cast(pl.Float32),
        )
        .with_columns(
            abs_dt_from_anchor_h=pl.when(pl.col("is_seen") > 0.5)
            .then(pl.col("dt_from_anchor_h").abs())
            .otherwise(9999.0)
            .cast(pl.Float32),
            active_span_h=(pl.col("age_hours") - pl.col("recency_hours")).clip(lower_bound=0.0).cast(pl.Float32),
            msgs_per_fav=((pl.col("msgs_14d") + 0.1) / (pl.col("favs_14d") + 1.0)).cast(pl.Float32),
            views_per_user_14d=((pl.col("views_14d") + 1.0) / (pl.col("uniq_users_14d") + 1.0)).cast(pl.Float32),
            vel_6h_24h=((pl.col("views_6h") * 4.0 + 0.1) / (pl.col("views_24h") + 1.0)).cast(pl.Float32),
            vel_24h_7d=((pl.col("views_24h") * 7.0 + 0.1) / (pl.col("views_7d") + 1.0)).cast(pl.Float32),
            cand_vs_anc_log_views=(pl.col("views_log") - pl.col("anc_views").fill_null(0.0).log1p()).cast(pl.Float32),
            cand_vs_anc_rec_h=(pl.col("recency_hours") - pl.col("anc_rec_h").fill_null(0.0)).cast(pl.Float32),
            cand_vs_anc_conv=(pl.col("conv_rate") - pl.col("anc_conv").fill_null(0.0)).cast(pl.Float32),
            cand_vs_anc_age_h=(pl.col("age_hours") - pl.col("anc_age_h").fill_null(0.0)).cast(pl.Float32),
            cand_rel_views_grp=(pl.col("views_14d") / (pl.col("_grp_v14").fill_null(0.0) + 1.0)).cast(pl.Float32),
        )
    )

    # Within-request list normalization (z-score and ratio to max)
    norm_cols = ["pers_sc", "rrf_sc", "rp3_sc", "rp3m_sc", "cov_sc", "cos_anc", "fresh_score"]
    norm_exprs = [pl.col("is_seen").sum().over("request_id").cast(pl.Float32).alias("req_n_seen_cands")]
    for c in norm_cols:
        norm_exprs.append(
            (
                (pl.col(c) - pl.col(c).mean().over("request_id"))
                / (pl.col(c).std().over("request_id").fill_null(0.0) + 1e-5)
            )
            .cast(pl.Float32)
            .alias(f"{c}_req_z")
        )
        norm_exprs.append(
            (pl.col(c) / (pl.col(c).max().over("request_id").fill_null(0.0) + 1e-5))
            .cast(pl.Float32)
            .alias(f"{c}_req_rmax")
        )

    drop_raw = [
        "user_id", "anchor_item_id", "anchor_view_offset_us", "microcat_id", "region_id",
        "location_id", "views", "anc_loc", "anc_views", "anc_rec_h", "anc_age_h", "anc_conv",
        "ui_last_t", "ui_first_t", "ui_last_fav_t", "_grp_v14",
    ]
    feat_df = feat_df.with_columns(norm_exprs).drop(drop_raw)

    if include_labels:
        targets = pl.read_parquet(split_dir / "targets.parquet").with_columns(
            pl.lit(1, dtype=pl.Int8).alias("label")
        )
        feat_df = feat_df.join(targets.lazy(), on=["request_id", "item_id"], how="left").with_columns(
            pl.col("label").fill_null(0).cast(pl.Int8)
        )

    out_df = feat_df.collect(engine="streaming")
    # Fill any remaining nulls/NaNs defensively
    f_cols = [
        c for c, dt in zip(out_df.columns, out_df.dtypes)
        if c not in ("request_id", "item_id", "label") and dt.is_float()
    ]
    out_df = out_df.with_columns([pl.col(c).fill_nan(0.0).fill_null(0.0) for c in f_cols])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(out_path)
    print(
        f"[features] saved {out_path} rows={out_df.height} cols={len(out_df.columns)} "
        f"features={len(f_cols)} in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return out_path
