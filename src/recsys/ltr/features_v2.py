"""Leak-free Feature Engineering v2 enricher (Session PPMI-SVD, Multi-Seed Cosines, User Profile, Post-Anchor, Extended Context)."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from ..data import CACHE, DAY, GROUP, HOUR, MESSAGE, ROOT, TIME, fingerprint
from ..retrieval import build_or_load_global_embeddings, build_or_load_item_stats
from ..retrieval.covis import _to_adj, build_or_load_covis
from ..retrieval.stats import split_cache_dir
from .train_gbdt import LTR_CACHE

LTR_CACHE_V2 = ROOT / "artifacts/ltr_cache_v2"


def _slice_split_dir(slice_name: str) -> Path:
    if slice_name in ("dev1", "dev2", "holdout"):
        return CACHE / slice_name
    return ROOT / "artifacts/train_splits" / slice_name


def build_or_load_i2v_svd_embeddings(
    split_dir: Path,
    req: pl.DataFrame,
    *,
    n_components: int = 48,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Factorize short-session (<=1h) covisitation graph via normalized PPMI-SVD (Item2Vec)."""
    cache_dir = split_cache_dir(split_dir)
    out_npz = cache_dir / "i2v_svd_emb.npz"
    meta_path = cache_dir / "i2v_svd_emb.meta.json"
    manifest = json.loads((split_dir / "manifest.json").read_text())
    sig = {
        "split_signature": manifest["signature"],
        "n_components": n_components,
        "builder": fingerprint(Path(__file__)),
        "version": 1,
    }
    if not force and out_npz.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == sig:
            d = np.load(out_npz)
            return d["item_ids"], d["embeddings"]

    t0 = time.perf_counter()
    covis_short, _, _ = build_or_load_covis(split_dir, req)
    if covis_short.height < 4:
        return np.zeros(0, dtype=np.int32), np.zeros((0, n_components), dtype=np.float16)

    src_arr = covis_short["src"].to_numpy()
    dst_arr = covis_short["dst"].to_numpy()
    w_arr = np.log1p(np.maximum(covis_short["w"].to_numpy().astype(np.float32), 0.0))
    del covis_short
    gc.collect()

    all_ids = np.unique(np.concatenate([src_arr, dst_arr]))
    n_i = len(all_ids)
    src_idx = np.searchsorted(all_ids, src_arr)
    dst_idx = np.searchsorted(all_ids, dst_arr)
    del src_arr, dst_arr

    # Symmetrize
    M = sp.csr_matrix((w_arr, (src_idx, dst_idx)), shape=(n_i, n_i), dtype=np.float32)
    M = (M + M.T) * 0.5
    del src_idx, dst_idx, w_arr
    gc.collect()

    deg = np.asarray(M.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg + 1.0), 0.0).astype(np.float32)
    D = sp.diags(inv_sqrt)
    M_norm = (D @ M @ D).astype(np.float32)
    del M, D, deg, inv_sqrt
    gc.collect()

    k = min(n_components, max(2, n_i - 1))
    _, s, Vt = randomized_svd(M_norm, n_components=k, n_iter=3, random_state=2027)
    del M_norm
    gc.collect()

    V = (Vt.T * np.sqrt(np.maximum(s, 1e-6))[None, :]).astype(np.float32)
    if k < n_components:
        V = np.pad(V, ((0, 0), (0, n_components - k)))
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    V = (V / np.maximum(norms, 1e-8)).astype(np.float16)
    item_ids = all_ids.astype(np.int32)

    np.savez(out_npz, item_ids=item_ids, embeddings=V)
    meta_path.write_text(json.dumps(sig))
    print(f"[i2v_svd_emb] items={len(item_ids)} dim={n_components} in {time.perf_counter() - t0:.2f}s", flush=True)
    return item_ids, V


def retrieve_i2v_candidates(
    split_dir: Path,
    req: pl.DataFrame,
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    top_k: int = 100,
    loc_boost: float = 1.15,
) -> tuple[list[list[int]], list[list[float]]]:
    """Retrieve top-K eligible candidates per request using cached Session PPMI-SVD Item2Vec embeddings."""
    t0 = time.perf_counter()
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])

    i2v_ids, i2v_f16 = build_or_load_i2v_svd_embeddings(split_dir, req)
    n_req = req.height
    if len(i2v_ids) == 0:
        return [[] for _ in range(n_req)], [[] for _ in range(n_req)]
    emb_f32 = i2v_f16.astype(np.float32)
    item_to_row = {int(it): idx for idx, it in enumerate(i2v_ids)}
    dim = emb_f32.shape[1]

    uh = (
        pl.read_parquet(split_dir / "user_history.parquet")
        .select("user_id", "item_id", "event_type", TIME)
        .with_columns(
            hours_ago=((cutoff - pl.col(TIME)).cast(pl.Float64) / HOUR).clip(lower_bound=0.0),
            ev_w=pl.when(pl.col("event_type") == MESSAGE)
            .then(4.0)
            .when(pl.col("event_type") == "favorite")
            .then(2.5)
            .otherwise(1.0),
        )
        .with_columns(w=(pl.col("ev_w") * (-pl.col("hours_ago") / 48.0).exp()).cast(pl.Float32))
        .sort(TIME, descending=True)
        .join(item_stats.select("item_id", *GROUP), on="item_id", how="inner")
        .group_by(["user_id", *GROUP], maintain_order=False)
        .head(15)
    )
    u_grp_vecs: dict[tuple[int, int, int], np.ndarray] = {}
    for u, cat, reg, items, ws in (
        uh.group_by(["user_id", *GROUP])
        .agg(pl.col("item_id").alias("items"), pl.col("w").alias("ws"))
        .iter_rows()
    ):
        acc = np.zeros(dim, dtype=np.float32)
        tot_w = 0.0
        for it, w in zip(items, ws):
            idx = item_to_row.get(int(it))
            if idx is not None:
                acc += float(w) * emb_f32[idx]
                tot_w += float(w)
        if tot_w > 0.0:
            norm = float(np.linalg.norm(acc))
            if norm > 1e-8:
                u_grp_vecs[int(u), int(cat), int(reg)] = acc / norm

    q_comb = np.zeros((n_req, dim), dtype=np.float32)
    for idx, (user, anchor, cat, reg) in enumerate(
        req.select("user_id", "anchor_item_id", *GROUP).iter_rows()
    ):
        a_row = item_to_row.get(int(anchor))
        va = emb_f32[a_row] if a_row is not None else None
        vg = u_grp_vecs.get((int(user), int(cat), int(reg)))
        comb = np.zeros(dim, dtype=np.float32)
        if va is not None:
            comb += 0.55 * va
        if vg is not None:
            comb += 0.45 * vg
        norm = float(np.linalg.norm(comb))
        if norm > 1e-8:
            q_comb[idx] = comb / norm

    req_groups = req.select(GROUP).unique()
    cat_sub = item_stats.join(req_groups, on=GROUP, how="semi").select(
        "item_id", *GROUP, "location_id", "recency_hours"
    )
    anc_locs = dict(
        req.select("anchor_item_id")
        .unique()
        .join(cat_sub.select(pl.col("item_id").alias("anchor_item_id"), "location_id"), on="anchor_item_id")
        .iter_rows()
    )
    emb_df = pl.DataFrame({"item_id": i2v_ids, "emb_row": np.arange(len(i2v_ids), dtype=np.int32)})
    cat_emb = cat_sub.join(emb_df, on="item_id", how="inner")

    grp_items: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c, r, its, rows, locs, recs in (
        cat_emb.group_by(GROUP)
        .agg(
            pl.col("item_id").alias("its"),
            pl.col("emb_row").alias("rows"),
            pl.col("location_id").alias("locs"),
            pl.col("recency_hours").alias("recs"),
        )
        .iter_rows()
    ):
        rec_arr = np.asarray(recs, dtype=np.float32)
        fresh = (0.85 + 0.15 * np.exp(-rec_arr / 72.0)).astype(np.float32)
        grp_items[(int(c), int(r))] = (
            np.asarray(its, dtype=np.int32),
            np.asarray(rows, dtype=np.int32),
            np.asarray(locs, dtype=np.int32),
            fresh,
        )

    req_by_group: dict[tuple[int, int], list[int]] = defaultdict(list)
    req_rows = req.select("user_id", "anchor_item_id", *GROUP).to_dicts()
    for idx, r in enumerate(req_rows):
        req_by_group[(int(r["microcat_id"]), int(r["region_id"]))].append(idx)

    out_items: list[list[int]] = [[] for _ in range(n_req)]
    out_scores: list[list[float]] = [[] for _ in range(n_req)]
    batch_size = 128

    for grp_key, req_indices in req_by_group.items():
        g_entry = grp_items.get(grp_key)
        if g_entry is None:
            continue
        g_its, g_rows, g_locs, g_fresh = g_entry
        if len(g_its) == 0:
            continue
        E_g = emb_f32[g_rows]
        for start in range(0, len(req_indices), batch_size):
            end = min(start + batch_size, len(req_indices))
            b_idx = req_indices[start:end]
            Q_b = q_comb[b_idx]
            S_b = np.maximum(Q_b @ E_g.T, 0.0) * g_fresh[None, :]
            for local_i, r_idx in enumerate(b_idx):
                if float(np.linalg.norm(Q_b[local_i])) < 1e-6:
                    continue
                meta = req_rows[r_idx]
                excl = blocked.get(meta["user_id"], set()) | {meta["anchor_item_id"]}
                anc_loc = anc_locs.get(meta["anchor_item_id"])
                scores_r = S_b[local_i]
                if anc_loc is not None:
                    scores_r[g_locs == anc_loc] *= loc_boost

                n_cand = len(scores_r)
                k_pull = min(n_cand, top_k + len(excl) + 5)
                if k_pull < n_cand:
                    top_idx = np.argpartition(scores_r, -k_pull)[-k_pull:]
                    top_idx = top_idx[np.argsort(-scores_r[top_idx], kind="mergesort")]
                else:
                    top_idx = np.argsort(-scores_r, kind="mergesort")

                its_r, scs_r = [], []
                for j in top_idx:
                    sc = float(scores_r[j])
                    if sc <= 0.0:
                        break
                    it = int(g_its[j])
                    if it in excl:
                        continue
                    its_r.append(it)
                    scs_r.append(sc)
                    if len(its_r) == top_k:
                        break
                out_items[r_idx] = its_r
                out_scores[r_idx] = scs_r

    print(f"[retrieve_i2v_candidates] in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_items, out_scores


def _centroid(items: list[int], ws: list[float], row_map: dict[int, int], emb: np.ndarray) -> np.ndarray | None:
    dim = emb.shape[1]
    acc = np.zeros(dim, dtype=np.float32)
    tot = 0.0
    for it, w in zip(items, ws):
        r = row_map.get(it)
        if r is not None:
            acc += w * emb[r]
            tot += w
    if tot <= 0.0:
        return None
    n = float(np.linalg.norm(acc))
    return (acc / n) if n > 1e-8 else None


def enrich_slice_v2(
    slice_name: str,
    *,
    in_dir: Path | None = None,
    out_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Enrich <in_dir>/<slice>.parquet -> <out_dir>/<slice>.parquet."""
    src_dir = in_dir or LTR_CACHE
    dst_dir = out_dir or LTR_CACHE_V2
    out_path = dst_dir / f"{slice_name}.parquet"
    if out_path.exists() and not force:
        print(f"[enrich_v2] {out_path} exists, skipping.", flush=True)
        return out_path

    t0 = time.perf_counter()
    split_dir = _slice_split_dir(slice_name)
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])

    req = pl.read_parquet(split_dir / "requests.parquet")
    item_stats = build_or_load_item_stats(split_dir)

    base = pl.read_parquet(src_dir / f"{slice_name}.parquet").sort("request_id", maintain_order=True)
    n_rows = base.height
    req_ids_col = base["request_id"].to_list()
    cand_items = base["item_id"].to_numpy()

    req_meta_map: dict[str, tuple[int, int, int, int, int]] = {
        q: (int(u), int(anc), int(anc_t), int(mc), int(rg))
        for q, u, anc, anc_t, mc, rg in req.select(
            "request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", *GROUP
        ).iter_rows()
    }
    req_idx_list = req["request_id"].to_list()
    req_str_to_idx = {q: i for i, q in enumerate(req_idx_list)}
    n_req = len(req_idx_list)
    row_req_idx = np.fromiter((req_str_to_idx[q] for q in req_ids_col), dtype=np.int32, count=n_rows)

    # 1) Load both embedding spaces (global SVD + session PPMI-SVD Item2Vec)
    g_ids, g_f16 = build_or_load_global_embeddings(split_dir)
    g_f32 = g_f16.astype(np.float32)
    g_map = {int(it): i for i, it in enumerate(g_ids)}
    g_dim = g_f32.shape[1]

    i2v_ids, i2v_f16 = build_or_load_i2v_svd_embeddings(split_dir, req)
    i2v_f32 = i2v_f16.astype(np.float32)
    i2v_map = {int(it): i for i, it in enumerate(i2v_ids)}
    i2v_dim = i2v_f32.shape[1] if len(i2v_ids) else 48
    del g_f16, i2v_f16

    # 2) User history & item_stats join for profile, post-anchor activity, and multi-seed vectors
    uh = (
        pl.read_parquet(split_dir / "user_history.parquet")
        .select("user_id", "item_id", "event_type", TIME)
        .join(
            item_stats.select("item_id", *GROUP, "views", "recency_hours", "conv_rate"),
            on="item_id",
            how="left",
        )
        .with_columns(
            hours_ago=((cutoff - pl.col(TIME)).cast(pl.Float64) / HOUR).clip(lower_bound=0.0),
            ev_w=pl.when(pl.col("event_type") == MESSAGE)
            .then(4.0)
            .when(pl.col("event_type") == "favorite")
            .then(2.5)
            .otherwise(1.0),
        )
        .with_columns(w=(pl.col("ev_w") * (-pl.col("hours_ago") / 48.0).exp()).cast(pl.Float32))
    )

    # User profile stats (overall)
    u_prof = (
        uh.group_by("user_id")
        .agg(
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("_uv"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("_uf"),
            (pl.col("event_type") == MESSAGE).sum().cast(pl.Float32).alias("_um"),
            pl.col("views").fill_null(0).cast(pl.Float32).log1p().mean().alias("u_hist_mean_views_log"),
            pl.col("recency_hours").fill_null(50.0).cast(pl.Float32).mean().alias("u_hist_mean_rec_h"),
            pl.col("conv_rate").fill_null(0.015).cast(pl.Float32).mean().alias("u_hist_mean_conv"),
        )
        .with_columns(
            u_msg_rate=((pl.col("_um") + 0.1) / (pl.col("_uv") + 10.0)).cast(pl.Float32),
            u_fav_rate=((pl.col("_uf") + 0.2) / (pl.col("_uv") + 10.0)).cast(pl.Float32),
        )
        .select("user_id", "u_msg_rate", "u_fav_rate", "u_hist_mean_views_log", "u_hist_mean_rec_h", "u_hist_mean_conv")
    )

    # User-group last message time
    ug_last_msg = (
        uh.filter(pl.col("event_type") == MESSAGE)
        .group_by(["user_id", *GROUP])
        .agg(
            (((cutoff - pl.col(TIME).max()).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .cast(pl.Float32)
            .alias("ug_hours_since_last_msg")
        )
    )

    # Post-anchor activity counts per request
    req_u_anc = req.select("request_id", "user_id", "anchor_view_offset_us", *GROUP)
    after_anc_all = (
        uh.join(req_u_anc.select("request_id", "user_id", "anchor_view_offset_us"), on="user_id")
        .filter(pl.col(TIME) > pl.col("anchor_view_offset_us"))
        .group_by("request_id")
        .agg(pl.len().cast(pl.Float32).alias("u_events_after_anc"))
    )
    after_anc_grp = (
        uh.join(req_u_anc, on=["user_id", *GROUP])
        .filter(pl.col(TIME) > pl.col("anchor_view_offset_us"))
        .group_by("request_id")
        .agg(pl.len().cast(pl.Float32).alias("ug_events_after_anc"))
    )

    # Group seeds per (user, group) ordered descending by time for multi-seed embeddings & covis
    ug_items_map: dict[tuple[int, int, int], list[tuple[int, str, float]]] = defaultdict(list)
    for u, mc, rg, it, ev, w in (
        uh.filter(pl.col("microcat_id").is_not_null())
        .sort(["user_id", *GROUP, TIME], descending=[False, False, False, True])
        .group_by(["user_id", *GROUP, "item_id", "event_type"], maintain_order=False)
        .agg(pl.col("w").sum(), pl.col(TIME).max().alias("_t"))
        .sort("_t", descending=True)
        .select("user_id", *GROUP, "item_id", "event_type", "w")
        .iter_rows()
    ):
        lst = ug_items_map[(int(u), int(mc), int(rg))]
        if len(lst) < 15:
            lst.append((int(it), str(ev), float(w)))

    # Build per-request multi-seed query vectors
    qg_last1 = np.zeros((n_req, g_dim), dtype=np.float32)
    qg_last3 = np.zeros((n_req, g_dim), dtype=np.float32)
    qg_fav = np.zeros((n_req, g_dim), dtype=np.float32)
    qg_msg = np.zeros((n_req, g_dim), dtype=np.float32)
    qg_pool_rows: list[np.ndarray | None] = [None] * n_req
    cos_anc_to_ugrp = np.zeros(n_req, dtype=np.float32)

    qi_anc = np.zeros((n_req, i2v_dim), dtype=np.float32)
    qi_grp = np.zeros((n_req, i2v_dim), dtype=np.float32)
    qi_last3 = np.zeros((n_req, i2v_dim), dtype=np.float32)
    qi_msg = np.zeros((n_req, i2v_dim), dtype=np.float32)

    # Also build per-request covis seed maps: user_msg_seeds, user_fav_seeds
    req_msg_seeds: list[list[tuple[int, float]]] = [[] for _ in range(n_req)]
    req_fav_seeds: list[list[tuple[int, float]]] = [[] for _ in range(n_req)]

    for r_i, q in enumerate(req_idx_list):
        u, anc, _, mc, rg = req_meta_map[q]
        seeds = ug_items_map.get((u, mc, rg), [])
        s_its = [x[0] for x in seeds]
        s_ws = [x[2] for x in seeds]
        fav_its = [x[0] for x in seeds if x[1] == "favorite"]
        fav_ws = [x[2] for x in seeds if x[1] == "favorite"]
        msg_its = [x[0] for x in seeds if x[1] == MESSAGE]
        msg_ws = [x[2] for x in seeds if x[1] == MESSAGE]

        req_msg_seeds[r_i] = list(zip(msg_its, msg_ws))
        req_fav_seeds[r_i] = list(zip(fav_its, fav_ws))

        # Global SVD multi-seed vectors
        v_all = _centroid(s_its, s_ws, g_map, g_f32)
        if anc in g_map and v_all is not None:
            cos_anc_to_ugrp[r_i] = float(np.dot(g_f32[g_map[anc]], v_all))

        if s_its:
            v1 = _centroid(s_its[:1], s_ws[:1], g_map, g_f32)
            if v1 is not None:
                qg_last1[r_i] = v1
            v3 = _centroid(s_its[:3], s_ws[:3], g_map, g_f32)
            if v3 is not None:
                qg_last3[r_i] = v3
            rows_p = [g_map[it] for it in s_its if it in g_map]
            if rows_p:
                qg_pool_rows[r_i] = g_f32[rows_p]  # (m, g_dim)
        if fav_its:
            vf = _centroid(fav_its, fav_ws, g_map, g_f32)
            if vf is not None:
                qg_fav[r_i] = vf
        if msg_its:
            vm = _centroid(msg_its, msg_ws, g_map, g_f32)
            if vm is not None:
                qg_msg[r_i] = vm

        # Item2Vec SVD vectors
        if anc in i2v_map:
            qi_anc[r_i] = i2v_f32[i2v_map[anc]]
        if s_its:
            vi_g = _centroid(s_its, s_ws, i2v_map, i2v_f32)
            if vi_g is not None:
                qi_grp[r_i] = vi_g
            vi_3 = _centroid(s_its[:3], s_ws[:3], i2v_map, i2v_f32)
            if vi_3 is not None:
                qi_last3[r_i] = vi_3
        if msg_its:
            vi_m = _centroid(msg_its, msg_ws, i2v_map, i2v_f32)
            if vi_m is not None:
                qi_msg[r_i] = vi_m

    # Compute candidate embedding dot products in chunks
    cos_last1_grp = np.zeros(n_rows, dtype=np.float32)
    cos_last3_grp = np.zeros(n_rows, dtype=np.float32)
    cos_user_favs = np.zeros(n_rows, dtype=np.float32)
    cos_user_msgs = np.zeros(n_rows, dtype=np.float32)
    cos_max_user_grp = np.zeros(n_rows, dtype=np.float32)

    g_cand_rows = np.fromiter((g_map.get(int(it), -1) for it in cand_items), dtype=np.int32, count=n_rows)
    v_idx = np.flatnonzero(g_cand_rows >= 0)
    chunk = 400_000
    for s in range(0, len(v_idx), chunk):
        e = min(s + chunk, len(v_idx))
        pos = v_idx[s:e]
        ev = g_f32[g_cand_rows[pos]]
        rq = row_req_idx[pos]
        cos_last1_grp[pos] = np.einsum("ij,ij->i", ev, qg_last1[rq])
        cos_last3_grp[pos] = np.einsum("ij,ij->i", ev, qg_last3[rq])
        cos_user_favs[pos] = np.einsum("ij,ij->i", ev, qg_fav[rq])
        cos_user_msgs[pos] = np.einsum("ij,ij->i", ev, qg_msg[rq])

    # Max cosine to any of user's last 15 group items (grouped per contiguous request)
    _, first_idx, counts = np.unique(row_req_idx, return_index=True, return_counts=True)
    for r_i, s_pos, ln in zip(row_req_idx[first_idx], first_idx, counts):
        pool_mat = qg_pool_rows[r_i]
        if pool_mat is None:
            continue
        sub_rows = g_cand_rows[s_pos : s_pos + ln]
        vm = sub_rows >= 0
        if vm.any():
            sims = g_f32[sub_rows[vm]] @ pool_mat.T
            cos_max_user_grp[s_pos : s_pos + ln][vm] = sims.max(axis=1)

    del g_f32, g_cand_rows, qg_last1, qg_last3, qg_fav, qg_msg, qg_pool_rows
    gc.collect()

    # Item2Vec candidate cosines
    i2v_cos_anc = np.zeros(n_rows, dtype=np.float32)
    i2v_cos_grp = np.zeros(n_rows, dtype=np.float32)
    i2v_cos_last3 = np.zeros(n_rows, dtype=np.float32)
    i2v_cos_msg = np.zeros(n_rows, dtype=np.float32)
    i2v_in_vocab = np.zeros(n_rows, dtype=np.float32)

    i2v_cand_rows = np.fromiter((i2v_map.get(int(it), -1) for it in cand_items), dtype=np.int32, count=n_rows)
    vi_idx = np.flatnonzero(i2v_cand_rows >= 0)
    i2v_in_vocab[vi_idx] = 1.0
    for s in range(0, len(vi_idx), chunk):
        e = min(s + chunk, len(vi_idx))
        pos = vi_idx[s:e]
        ev = i2v_f32[i2v_cand_rows[pos]]
        rq = row_req_idx[pos]
        i2v_cos_anc[pos] = np.einsum("ij,ij->i", ev, qi_anc[rq])
        i2v_cos_grp[pos] = np.einsum("ij,ij->i", ev, qi_grp[rq])
        i2v_cos_last3[pos] = np.einsum("ij,ij->i", ev, qi_last3[rq])
        i2v_cos_msg[pos] = np.einsum("ij,ij->i", ev, qi_msg[rq])

    del i2v_f32, i2v_cand_rows, qi_anc, qi_grp, qi_last3, qi_msg
    gc.collect()

    # 3) Separated Anchor Co-Visitation & User Message/Favorite Seed Co-Visitation
    cov_short, cov_24h, cov_msg = build_or_load_covis(split_dir, req)
    seed_pool = set(req["anchor_item_id"].to_list())
    for lst in req_msg_seeds:
        seed_pool.update(it for it, _ in lst)
    for lst in req_fav_seeds:
        seed_pool.update(it for it, _ in lst)
    seed_df = pl.DataFrame({"src": list(seed_pool)}, schema={"src": pl.Int32})

    adj_s = _to_adj(cov_short.join(seed_df, on="src", how="semi"))
    adj_24 = _to_adj(cov_24h.join(seed_df, on="src", how="semi"))
    adj_m = _to_adj(cov_msg.join(seed_df, on="src", how="semi"))
    del cov_short, cov_24h, cov_msg, seed_df
    gc.collect()

    anc_cov_short = np.zeros(n_rows, dtype=np.float32)
    anc_cov_24h = np.zeros(n_rows, dtype=np.float32)
    anc_cov_msg = np.zeros(n_rows, dtype=np.float32)
    cov_from_u_msgs = np.zeros(n_rows, dtype=np.float32)
    cov_from_u_favs = np.zeros(n_rows, dtype=np.float32)

    for r_i, s_pos, ln in zip(row_req_idx[first_idx], first_idx, counts):
        q = req_idx_list[r_i]
        _, anc, _, _, _ = req_meta_map[q]
        c_slice = cand_items[s_pos : s_pos + ln]

        def _lookup_adj(adj_map: dict[int, tuple[np.ndarray, np.ndarray]], src_id: int) -> dict[int, float]:
            entry = adj_map.get(src_id)
            if entry is None:
                return {}
            return {int(d): float(w) for d, w in zip(entry[0].tolist(), entry[1].tolist())}

        ms_anc = _lookup_adj(adj_s, anc)
        m24_anc = _lookup_adj(adj_24, anc)
        mm_anc = _lookup_adj(adj_m, anc)

        msg_acc: dict[int, float] = defaultdict(float)
        for sid, sw in req_msg_seeds[r_i]:
            for d, w in _lookup_adj(adj_24, sid).items():
                msg_acc[d] += sw * w
            for d, w in _lookup_adj(adj_m, sid).items():
                msg_acc[d] += 1.5 * sw * w

        fav_acc: dict[int, float] = defaultdict(float)
        for sid, sw in req_fav_seeds[r_i]:
            for d, w in _lookup_adj(adj_24, sid).items():
                fav_acc[d] += sw * w

        for j, it in enumerate(c_slice.tolist()):
            idx_row = s_pos + j
            if ms_anc:
                anc_cov_short[idx_row] = ms_anc.get(it, 0.0)
            if m24_anc:
                anc_cov_24h[idx_row] = m24_anc.get(it, 0.0)
            if mm_anc:
                anc_cov_msg[idx_row] = mm_anc.get(it, 0.0)
            if msg_acc:
                cov_from_u_msgs[idx_row] = msg_acc.get(it, 0.0)
            if fav_acc:
                cov_from_u_favs[idx_row] = fav_acc.get(it, 0.0)

    del adj_s, adj_24, adj_m
    gc.collect()

    # 4) Attach all vector features + join user/anchor profile features + extended list normalizations
    anc_stats_req = (
        req.select("request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", *GROUP)
        .join(
            item_stats.select(
                pl.col("item_id").alias("anchor_item_id"),
                pl.col("fresh_score").cast(pl.Float32).alias("anc_fresh_score"),
                pl.col("msgs_14d").cast(pl.Float32).alias("anc_msgs_14d"),
                pl.col("views_24h").cast(pl.Float32).alias("anc_views_24h"),
            ),
            on="anchor_item_id",
            how="left",
        )
        .join(u_prof, on="user_id", how="left")
        .join(ug_last_msg, on=["user_id", *GROUP], how="left")
        .join(after_anc_all, on="request_id", how="left")
        .join(after_anc_grp, on="request_id", how="left")
        .with_columns(
            hour_of_day=((pl.col("anchor_view_offset_us") // HOUR) % 24).cast(pl.Float64),
        )
        .with_columns(
            anc_hour_sin=(pl.col("hour_of_day") * (2.0 * math.pi / 24.0)).sin().cast(pl.Float32),
            anc_hour_cos=(pl.col("hour_of_day") * (2.0 * math.pi / 24.0)).cos().cast(pl.Float32),
            anc_fresh_score=pl.col("anc_fresh_score").fill_null(0.0),
            anc_msgs_14d=pl.col("anc_msgs_14d").fill_null(0.0),
            anc_views_24h=pl.col("anc_views_24h").fill_null(0.0),
            u_msg_rate=pl.col("u_msg_rate").fill_null(0.01),
            u_fav_rate=pl.col("u_fav_rate").fill_null(0.02),
            u_hist_mean_views_log=pl.col("u_hist_mean_views_log").fill_null(2.0),
            u_hist_mean_rec_h=pl.col("u_hist_mean_rec_h").fill_null(50.0),
            u_hist_mean_conv=pl.col("u_hist_mean_conv").fill_null(0.015),
            ug_hours_since_last_msg=pl.col("ug_hours_since_last_msg").fill_null(9999.0),
            u_events_after_anc=pl.col("u_events_after_anc").fill_null(0.0),
            ug_events_after_anc=pl.col("ug_events_after_anc").fill_null(0.0),
        )
        .select(
            "request_id",
            "anc_fresh_score", "anc_msgs_14d", "anc_views_24h", "anc_hour_sin", "anc_hour_cos",
            "u_msg_rate", "u_fav_rate", "u_hist_mean_views_log", "u_hist_mean_rec_h", "u_hist_mean_conv",
            "ug_hours_since_last_msg", "u_events_after_anc", "ug_events_after_anc",
        )
    )

    new_cols_df = base.with_columns(
        pl.Series("cos_last1_grp", cos_last1_grp, dtype=pl.Float32),
        pl.Series("cos_last3_grp", cos_last3_grp, dtype=pl.Float32),
        pl.Series("cos_user_favs", cos_user_favs, dtype=pl.Float32),
        pl.Series("cos_user_msgs", cos_user_msgs, dtype=pl.Float32),
        pl.Series("cos_max_user_grp", cos_max_user_grp, dtype=pl.Float32),
        pl.Series("cos_anc_to_ugrp", cos_anc_to_ugrp[row_req_idx], dtype=pl.Float32),
        pl.Series("i2v_cos_anc", i2v_cos_anc, dtype=pl.Float32),
        pl.Series("i2v_cos_grp", i2v_cos_grp, dtype=pl.Float32),
        pl.Series("i2v_cos_last3", i2v_cos_last3, dtype=pl.Float32),
        pl.Series("i2v_cos_msg", i2v_cos_msg, dtype=pl.Float32),
        pl.Series("i2v_in_vocab", i2v_in_vocab, dtype=pl.Float32),
        pl.Series("anc_cov_short", anc_cov_short, dtype=pl.Float32),
        pl.Series("anc_cov_24h", anc_cov_24h, dtype=pl.Float32),
        pl.Series("anc_cov_msg", anc_cov_msg, dtype=pl.Float32),
        pl.Series("cov_from_u_msgs", cov_from_u_msgs, dtype=pl.Float32),
        pl.Series("cov_from_u_favs", cov_from_u_favs, dtype=pl.Float32),
    ).join(anc_stats_req, on="request_id", how="left")

    # Derived diffs, lifts, and seen-vs-unseen competition features
    new_cols_df = new_cols_df.with_columns(
        cand_views_diff_u_pref=(pl.col("views_log") - pl.col("u_hist_mean_views_log")).cast(pl.Float32),
        cand_rec_diff_u_pref=(pl.col("recency_hours") - pl.col("u_hist_mean_rec_h")).cast(pl.Float32),
        rp3_msg_lift=(pl.col("rp3m_sc") / (pl.col("rp3_sc") + 1e-4)).cast(pl.Float32),
        cov_msg_lift=(pl.col("cov_msg") / (pl.col("cov_24h") + 1e-4)).cast(pl.Float32),
        live_conv_24h=((pl.col("msgs_24h") + 0.05) / (pl.col("views_24h") + 3.0)).cast(pl.Float32),
        live_fav_24h=((pl.col("favs_24h") + 0.1) / (pl.col("views_24h") + 3.0)).cast(pl.Float32),
        req_max_pers_sc=pl.col("pers_sc").max().over("request_id").cast(pl.Float32),
        req_n_fav_cands=(pl.col("ui_n_favs") > 0).sum().over("request_id").cast(pl.Float32),
        req_n_repeat_cands=(pl.col("is_repeat_view") > 0.5).sum().over("request_id").cast(pl.Float32),
        req_max_rp3_sc=pl.col("rp3_sc").max().over("request_id").cast(pl.Float32),
        req_max_cos_glob=pl.col("cos_glob").max().over("request_id").cast(pl.Float32),
        _max_seen_rrf=pl.when(pl.col("is_seen") > 0.5).then(pl.col("rrf_sc")).otherwise(0.0).max().over("request_id"),
        _max_seen_rp3=pl.when(pl.col("is_seen") > 0.5).then(pl.col("rp3_sc")).otherwise(0.0).max().over("request_id"),
    ).with_columns(
        cand_rrf_minus_seen=(pl.col("rrf_sc") - pl.col("_max_seen_rrf")).cast(pl.Float32),
        cand_rp3_minus_seen=(pl.col("rp3_sc") - pl.col("_max_seen_rp3")).cast(pl.Float32),
    ).drop("_max_seen_rrf", "_max_seen_rp3")

    ext_norm_cols = [
        "cos_glob", "cos_grp", "cos_max_user_grp", "i2v_cos_anc", "i2v_cos_grp",
        "rp3mu_sc", "cov_msg", "cov_short", "cov_anc", "anc_cov_msg",
        "recency_hours", "age_hours", "conv_rate", "vel_24h_7d", "ui_hours_since_last", "ease_sc",
    ]
    ext_exprs = []
    for c in ext_norm_cols:
        ext_exprs.append(
            (
                (pl.col(c) - pl.col(c).mean().over("request_id"))
                / (pl.col(c).std().over("request_id").fill_null(0.0) + 1e-5)
            )
            .cast(pl.Float32)
            .alias(f"{c}_req_z")
        )
        ext_exprs.append(
            (pl.col(c) / (pl.col(c).max().over("request_id").fill_null(0.0) + 1e-5))
            .cast(pl.Float32)
            .alias(f"{c}_req_rmax")
        )

    out_df = new_cols_df.with_columns(ext_exprs)
    f_cols = [
        c for c, dt in zip(out_df.columns, out_df.dtypes)
        if c not in ("request_id", "item_id", "label") and dt.is_float()
    ]
    out_df = out_df.with_columns([pl.col(c).fill_nan(0.0).fill_null(0.0) for c in f_cols])

    dst_dir.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(out_path)
    print(
        f"[enrich_v2:{slice_name}] rows={out_df.height} cols={len(out_df.columns)} "
        f"features={len(f_cols)} in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return out_path
