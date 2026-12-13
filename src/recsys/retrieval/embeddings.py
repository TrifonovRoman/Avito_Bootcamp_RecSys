"""Global cross-group Spectral SVD + ProNE-style graph embeddings & retriever."""

from __future__ import annotations

import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from ..data import DAY, GROUP, HOUR, MESSAGE, TIME, fingerprint
from .stats import scan_history_asof, split_cache_dir


def build_or_load_global_embeddings(
    split_dir: Path,
    *,
    lookback_days: int = 14,
    min_item_users: int = 2,
    min_user_items: int = 2,
    n_components: int = 48,
    prone_blend: float = 0.4,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build or load global cross-group L2-normalized item embeddings (int32 item_ids, float16 emb).

    Trained strictly on events in [cutoff - lookback_days, cutoff] across ALL groups,
    then enhanced with 1-step ProNE-style normalized graph propagation.
    """
    cache_dir = split_cache_dir(split_dir)
    out_npz = cache_dir / "global_svd_emb.npz"
    meta_path = cache_dir / "global_svd_emb.meta.json"

    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])
    sig = {
        "split_signature": manifest["signature"],
        "cutoff_us": cutoff,
        "lookback_days": lookback_days,
        "min_item_users": min_item_users,
        "min_user_items": min_user_items,
        "n_components": n_components,
        "prone_blend": prone_blend,
        "builder": fingerprint(Path(__file__)),
        "version": 1,
    }
    if not force and out_npz.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == sig:
            data = np.load(out_npz)
            return data["item_ids"], data["embeddings"]

    t0 = time.perf_counter()
    # Global interactions across all groups in lookback window
    ev = (
        scan_history_asof(cutoff, lookback_days=lookback_days)
        .select("user_id", "item_id", "event_type", TIME)
        .group_by(["user_id", "item_id", "event_type"])
        .agg(pl.col(TIME).max())
        .with_columns(
            age_days=((cutoff - pl.col(TIME)).cast(pl.Float64) / DAY).clip(lower_bound=0.0),
            ev_w=pl.when(pl.col("event_type") == MESSAGE)
            .then(6.0)
            .when(pl.col("event_type") == "favorite")
            .then(3.0)
            .otherwise(1.0),
        )
        .with_columns(
            w=(pl.col("ev_w") * (-pl.col("age_days") / 7.0).exp()).cast(pl.Float32)
        )
        .group_by("user_id", "item_id")
        .agg(pl.col("w").sum())
        .collect(engine="streaming")
    )

    # Filter to active core (items with >= min_item_users, users with >= min_user_items)
    good_items = ev.group_by("item_id").len().filter(pl.col("len") >= min_item_users).select("item_id")
    ev = ev.join(good_items, on="item_id", how="semi")
    good_users = ev.group_by("user_id").len().filter(pl.col("len") >= min_user_items).select("user_id")
    ev = ev.join(good_users, on="user_id", how="semi")

    u_arr = ev["user_id"].to_numpy()
    i_arr = ev["item_id"].to_numpy()
    w_arr = ev["w"].to_numpy().astype(np.float32)
    del ev, good_items, good_users
    gc.collect()

    uniq_u, u_idx = np.unique(u_arr, return_inverse=True)
    uniq_i, i_idx = np.unique(i_arr, return_inverse=True)
    n_u = len(uniq_u)
    n_i = len(uniq_i)
    del u_arr, i_arr
    gc.collect()

    R = sp.csr_matrix((w_arr, (u_idx, i_idx)), shape=(n_u, n_i), dtype=np.float32)
    del u_idx, i_idx, w_arr
    gc.collect()

    d_u = np.asarray(R.sum(axis=1)).ravel()
    d_i = np.asarray(R.sum(axis=0)).ravel()
    inv_sqrt_du = np.where(d_u > 0, 1.0 / np.sqrt(d_u + 1.0), 0.0).astype(np.float32)
    inv_sqrt_di = np.where(d_i > 0, 1.0 / np.sqrt(d_i + 1.0), 0.0).astype(np.float32)

    R_norm = (sp.diags(inv_sqrt_du) @ R @ sp.diags(inv_sqrt_di)).astype(np.float32)
    del R
    gc.collect()

    k = min(n_components, max(2, min(n_u, n_i) - 1))
    _, s, Vt = randomized_svd(R_norm, n_components=k, n_iter=3, random_state=2027)
    # Spectral weighting s^0.75
    V = (Vt.T * (np.maximum(s, 1e-6) ** 0.75)[None, :]).astype(np.float32)

    # 1-step ProNE-style graph spectral propagation: R_norm^T @ (R_norm @ V)
    if prone_blend > 0.0:
        V_prop = R_norm.T @ (R_norm @ V)
        V = (1.0 - prone_blend) * V + prone_blend * V_prop.astype(np.float32)

    del R_norm
    gc.collect()

    norms = np.linalg.norm(V, axis=1, keepdims=True)
    V = (V / np.maximum(norms, 1e-8)).astype(np.float16)
    item_ids = uniq_i.astype(np.int32)

    np.savez(out_npz, item_ids=item_ids, embeddings=V)
    meta_path.write_text(json.dumps(sig))
    print(
        f"[global_svd_emb] items={len(item_ids)} users={n_u} dim={k} in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return item_ids, V


def _build_query_vectors(
    split_dir: Path,
    req: pl.DataFrame,
    item_stats: pl.DataFrame,
    item_to_row: dict[int, int],
    emb_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (q_combined, q_anchor, q_user_group, q_user_global) L2-normalized per request."""
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])
    dim = emb_f32.shape[1]
    n_req = req.height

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
    )

    # Global user vectors (last 30 events across ALL groups)
    uh_glob = uh.group_by("user_id", maintain_order=False).head(30)
    u_glob_vecs: dict[int, np.ndarray] = {}
    for u, items, ws in (
        uh_glob.group_by("user_id")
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
                u_glob_vecs[int(u)] = acc / norm

    # Group user vectors (last 15 events in same as-of catalog group)
    uh_grp = (
        uh.join(item_stats.select("item_id", *GROUP), on="item_id", how="inner")
        .group_by(["user_id", *GROUP], maintain_order=False)
        .head(15)
    )
    u_grp_vecs: dict[tuple[int, int, int], np.ndarray] = {}
    for u, cat, reg, items, ws in (
        uh_grp.group_by(["user_id", *GROUP])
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

    q_anc = np.zeros((n_req, dim), dtype=np.float32)
    q_grp = np.zeros((n_req, dim), dtype=np.float32)
    q_glob = np.zeros((n_req, dim), dtype=np.float32)
    q_comb = np.zeros((n_req, dim), dtype=np.float32)

    for idx, (user, anchor, cat, reg) in enumerate(
        req.select("user_id", "anchor_item_id", *GROUP).iter_rows()
    ):
        a_row = item_to_row.get(int(anchor))
        va = emb_f32[a_row] if a_row is not None else None
        vg = u_grp_vecs.get((int(user), int(cat), int(reg)))
        vx = u_glob_vecs.get(int(user))

        if va is not None:
            q_anc[idx] = va
        if vg is not None:
            q_grp[idx] = vg
        if vx is not None:
            q_glob[idx] = vx

        comb = np.zeros(dim, dtype=np.float32)
        if va is not None:
            comb += 0.45 * va
        if vg is not None:
            comb += 0.35 * vg
        if vx is not None:
            comb += 0.20 * vx
        norm = float(np.linalg.norm(comb))
        if norm > 1e-8:
            q_comb[idx] = comb / norm

    return q_comb, q_anc, q_grp, q_glob


def retrieve_global_embeddings(
    split_dir: Path,
    req: pl.DataFrame,
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    top_k: int = 100,
    loc_boost: float = 1.15,
) -> tuple[
    list[list[int]],
    list[list[float]],
    np.ndarray,
    dict[int, int],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Retrieve top-K eligible candidates per request using global cross-group SVD/ProNE embeddings.

    Also returns (emb_f32, item_to_row, (q_anc, q_grp, q_glob)) for fast feature scoring!
    """
    t0 = time.perf_counter()
    item_ids, emb_f16 = build_or_load_global_embeddings(split_dir)
    emb_f32 = emb_f16.astype(np.float32)
    item_to_row = {int(it): idx for idx, it in enumerate(item_ids)}

    q_comb, q_anc, q_grp, q_glob = _build_query_vectors(
        split_dir, req, item_stats, item_to_row, emb_f32
    )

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

    # Group catalog items that exist in embedding vocabulary
    emb_df = pl.DataFrame({"item_id": item_ids, "emb_row": np.arange(len(item_ids), dtype=np.int32)})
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

    n_req = req.height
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
        E_g = emb_f32[g_rows]  # (n_i_g, dim)

        for start in range(0, len(req_indices), batch_size):
            end = min(start + batch_size, len(req_indices))
            b_idx = req_indices[start:end]
            Q_b = q_comb[b_idx]  # (b, dim)
            # Skip all-zero query vectors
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

    print(f"[retrieve_global_embeddings] in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_items, out_scores, emb_f32, item_to_row, (q_anc, q_grp, q_glob)
