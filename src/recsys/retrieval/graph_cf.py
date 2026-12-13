"""Group-local Bipartite Graph Collaborative Filtering: RP3beta, RP3_to_msg, Multi-Hop, Anchor RP3, and EASE^R / GF-CF."""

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

from ..data import DAY, GROUP, MESSAGE, TIME
from .stats import scan_history_asof


def _top_k_from_dense_row(
    scores_row: np.ndarray,
    item_ids: np.ndarray,
    excl: set[int],
    top_k: int,
) -> tuple[list[int], list[float]]:
    n = len(scores_row)
    if n == 0:
        return [], []
    k_cand = min(n, top_k + len(excl) + 5)
    if k_cand < n:
        idx = np.argpartition(scores_row, -k_cand)[-k_cand:]
        idx = idx[np.argsort(-scores_row[idx], kind="mergesort")]
    else:
        idx = np.argsort(-scores_row, kind="mergesort")

    out_items: list[int] = []
    out_scores: list[float] = []
    for j in idx:
        sc = float(scores_row[j])
        if sc <= 0.0:
            break
        it = int(item_ids[j])
        if it in excl:
            continue
        out_items.append(it)
        out_scores.append(sc)
        if len(out_items) == top_k:
            break
    return out_items, out_scores


def retrieve_graph_cf_all(
    split_dir: Path,
    req: pl.DataFrame,
    seeds_per_req: list[list[tuple[int, float]]],
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    lookback_days: int = 14,
    top_k: int = 120,
    rp3_alpha: float = 1.0,
    rp3_beta: float = 0.6,
    ease_lambda: float = 200.0,
    ease_max_items: int = 800,
    gfcf_rank: int = 32,
    run_rp3: bool = True,
    run_rp3_msg: bool = True,
    run_rp3_multihop: bool = True,
    run_rp3_anchor: bool = True,
    run_ease: bool = True,
) -> dict[str, tuple[list[list[int]], list[list[float]]]]:
    """Compute multiple group-local graph CF signals in a single pass over interactions.

    Returns a dict mapping signal name -> (items_per_req, scores_per_req) for each enabled signal:
      - "rp3": standard 3-hop RP3beta
      - "rp3_msg": asymmetric message-targeted RP3beta (target side upweights messages)
      - "rp3_multihop": 3-hop + 0.35 * 5-hop bipartite diffusion
      - "rp3_anchor": 3-hop RP3beta seeded strictly from anchor_item_id
      - "ease": group-local EASE^R + randomized GF-CF
    """
    t0 = time.perf_counter()
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])

    req_groups = req.select(GROUP).unique()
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
        .group_by(["user_id", "item_id", "event_type", *GROUP])
        .agg(pl.col(TIME).max())
        .with_columns(
            age_days=((cutoff - pl.col(TIME)).cast(pl.Float64) / DAY).clip(lower_bound=0.0),
            ev_w=pl.when(pl.col("event_type") == MESSAGE)
            .then(6.0)
            .when(pl.col("event_type") == "favorite")
            .then(3.0)
            .otherwise(1.0),
            ev_w_msg=pl.when(pl.col("event_type") == MESSAGE)
            .then(12.0)
            .when(pl.col("event_type") == "favorite")
            .then(3.0)
            .otherwise(0.35),
        )
        .with_columns(
            decay=(-pl.col("age_days") / 7.0).exp()
        )
        .with_columns(
            w=(pl.col("ev_w") * pl.col("decay")).cast(pl.Float32),
            w_msg=(pl.col("ev_w_msg") * pl.col("decay")).cast(pl.Float32),
        )
        .group_by("user_id", *GROUP, "item_id")
        .agg(pl.col("w").sum(), pl.col("w_msg").sum())
        .sort(["microcat_id", "region_id"])
        .collect(engine="streaming")
    )

    req_by_group: dict[tuple[int, int], list[int]] = defaultdict(list)
    req_rows = req.select("user_id", "anchor_item_id", *GROUP).to_dicts()
    for idx, r in enumerate(req_rows):
        req_by_group[(int(r["microcat_id"]), int(r["region_id"]))].append(idx)

    loc_fresh_map: dict[int, tuple[int, float]] = {
        int(it): (int(loc), 0.85 + 0.15 * float(np.exp(-float(rec) / 72.0)))
        for it, loc, rec in item_stats.join(req_groups, on=GROUP, how="semi")
        .select("item_id", "location_id", "recency_hours")
        .iter_rows()
    }

    n_req = len(req_rows)
    enabled = {
        "rp3": run_rp3,
        "rp3_msg": run_rp3_msg,
        "rp3_multihop": run_rp3_multihop,
        "rp3_anchor": run_rp3_anchor,
        "ease": run_ease,
    }
    results: dict[str, tuple[list[list[int]], list[list[float]]]] = {
        name: ([[] for _ in range(n_req)], [[] for _ in range(n_req)])
        for name, flag in enabled.items()
        if flag
    }

    partitions = ev.partition_by(GROUP, as_dict=True, maintain_order=False)
    del ev
    gc.collect()

    batch_size = 128

    for grp_key, req_indices in req_by_group.items():
        gdf = partitions.get(grp_key)
        if gdf is None or gdf.height < 2:
            continue

        u_arr = gdf["user_id"].to_numpy()
        i_arr = gdf["item_id"].to_numpy()
        w_arr = gdf["w"].to_numpy().astype(np.float32)
        w_msg_arr = gdf["w_msg"].to_numpy().astype(np.float32)

        uniq_u, u_idx = np.unique(u_arr, return_inverse=True)
        uniq_i, i_idx = np.unique(i_arr, return_inverse=True)
        n_u = len(uniq_u)
        n_i = len(uniq_i)
        if n_u < 2 or n_i < 2:
            continue

        item_to_col = {int(it): j for j, it in enumerate(uniq_i)}
        R = sp.csr_matrix((w_arr, (u_idx, i_idx)), shape=(n_u, n_i), dtype=np.float32)

        # Build query matrix Q (user seeds + anchor) and Q_anc (anchor only)
        q_rows, q_cols, q_vals = [], [], []
        qa_rows, qa_cols, qa_vals = [], [], []
        for local_r, r_idx in enumerate(req_indices):
            for seed_id, sw in seeds_per_req[r_idx]:
                col = item_to_col.get(seed_id)
                if col is not None:
                    q_rows.append(local_r)
                    q_cols.append(col)
                    q_vals.append(float(sw))
            anc_col = item_to_col.get(int(req_rows[r_idx]["anchor_item_id"]))
            if anc_col is not None:
                qa_rows.append(local_r)
                qa_cols.append(anc_col)
                qa_vals.append(1.0)

        if not q_rows:
            continue
        n_req_g = len(req_indices)
        Q = sp.csr_matrix(
            (np.asarray(q_vals, dtype=np.float32), (q_rows, q_cols)),
            shape=(n_req_g, n_i),
            dtype=np.float32,
        )
        Q_anc = (
            sp.csr_matrix(
                (np.asarray(qa_vals, dtype=np.float32), (qa_rows, qa_cols)),
                shape=(n_req_g, n_i),
                dtype=np.float32,
            )
            if qa_rows
            else None
        )

        col_fresh = np.ones(n_i, dtype=np.float32)
        col_locs = np.full(n_i, -1, dtype=np.int32)
        for j, it in enumerate(uniq_i):
            info = loc_fresh_map.get(int(it))
            if info is not None:
                col_locs[j] = info[0]
                col_fresh[j] = info[1]

        need_rp3_base = run_rp3 or run_rp3_msg or run_rp3_multihop or run_rp3_anchor
        if need_rp3_base:
            d_u = np.asarray(R.sum(axis=1)).ravel()
            d_i = np.asarray(R.sum(axis=0)).ravel()
            inv_du = np.where(d_u > 0, np.power(d_u, -rp3_alpha), 0.0).astype(np.float32)
            inv_di_a = np.where(d_i > 0, np.power(d_i, -rp3_alpha), 0.0).astype(np.float32)
            inv_di_b = np.where(d_i > 0, np.power(d_i + 1.0, -rp3_beta), 0.0).astype(np.float32)

            P_ui = sp.diags(inv_du) @ R
            P_iu = sp.diags(inv_di_a) @ R.T

            P_ui_msg = None
            inv_di_b_msg = None
            if run_rp3_msg:
                R_msg = sp.csr_matrix((w_msg_arr, (u_idx, i_idx)), shape=(n_u, n_i), dtype=np.float32)
                d_u_m = np.asarray(R_msg.sum(axis=1)).ravel()
                d_i_m = np.asarray(R_msg.sum(axis=0)).ravel()
                inv_du_m = np.where(d_u_m > 0, np.power(d_u_m, -rp3_alpha), 0.0).astype(np.float32)
                inv_di_b_msg = np.where(d_i_m > 0, np.power(d_i_m + 1.0, -rp3_beta), 0.0).astype(np.float32)
                P_ui_msg = sp.diags(inv_du_m) @ R_msg

            def _record_batch(name: str, S_b: np.ndarray, start: int, end: int) -> None:
                out_its, out_scs = results[name]
                for b_i, r_idx in enumerate(req_indices[start:end]):
                    row_meta = req_rows[r_idx]
                    excl = blocked.get(row_meta["user_id"], set()) | {row_meta["anchor_item_id"]}
                    anc_info = loc_fresh_map.get(row_meta["anchor_item_id"])
                    scores_r = S_b[b_i]
                    if anc_info is not None:
                        scores_r[col_locs == anc_info[0]] *= 1.2
                    its, scs = _top_k_from_dense_row(scores_r, uniq_i, excl, top_k)
                    out_its[r_idx] = its
                    out_scs[r_idx] = scs

            for start in range(0, n_req_g, batch_size):
                end = min(start + batch_size, n_req_g)
                Q_b = Q[start:end]
                U_b = Q_b @ P_iu  # (b, n_u)

                if run_rp3 or run_rp3_multihop:
                    H1 = (U_b @ P_ui).toarray().astype(np.float32)
                    if run_rp3:
                        S_rp3 = H1 * inv_di_b[None, :] * col_fresh[None, :]
                        _record_batch("rp3", S_rp3, start, end)
                    if run_rp3_multihop:
                        # 5-hop bipartite diffusion: H1 @ P_iu @ P_ui
                        H2 = ((sp.csr_matrix(H1) @ P_iu) @ P_ui).toarray().astype(np.float32)
                        S_multi = (H1 + 0.35 * H2) * inv_di_b[None, :] * col_fresh[None, :]
                        _record_batch("rp3_multihop", S_multi, start, end)

                if run_rp3_msg and P_ui_msg is not None and inv_di_b_msg is not None:
                    S_msg = ((U_b @ P_ui_msg).toarray().astype(np.float32)) * inv_di_b_msg[None, :] * col_fresh[None, :]
                    _record_batch("rp3_msg", S_msg, start, end)

                if run_rp3_anchor and Q_anc is not None:
                    S_anc = ((Q_anc[start:end] @ P_iu) @ P_ui).toarray().astype(np.float32)
                    S_anc *= inv_di_b[None, :] * col_fresh[None, :]
                    _record_batch("rp3_anchor", S_anc, start, end)

        if run_ease:
            if n_i <= ease_max_items:
                G = (R.T @ R).toarray().astype(np.float32)
                G[np.diag_indices(n_i)] += ease_lambda
                try:
                    P = np.linalg.inv(G)
                    B = -P / np.diag(P)[None, :]
                    np.fill_diagonal(B, 0.0)
                except np.linalg.LinAlgError:
                    B = None
                if B is not None:
                    out_its, out_scs = results["ease"]
                    for start in range(0, n_req_g, batch_size):
                        end = min(start + batch_size, n_req_g)
                        S_b = np.maximum((Q[start:end] @ B).astype(np.float32), 0.0) * col_fresh[None, :]
                        for b_i, r_idx in enumerate(req_indices[start:end]):
                            row_meta = req_rows[r_idx]
                            excl = blocked.get(row_meta["user_id"], set()) | {row_meta["anchor_item_id"]}
                            anc_info = loc_fresh_map.get(row_meta["anchor_item_id"])
                            scores_r = S_b[b_i]
                            if anc_info is not None:
                                scores_r[col_locs == anc_info[0]] *= 1.2
                            its, scs = _top_k_from_dense_row(scores_r, uniq_i, excl, top_k)
                            out_its[r_idx] = its
                            out_scs[r_idx] = scs
            else:
                d_i = np.asarray(R.sum(axis=0)).ravel()
                top_cols = np.argpartition(d_i, -ease_max_items)[-ease_max_items:]
                R_sub = R[:, top_cols]
                G_sub = (R_sub.T @ R_sub).toarray().astype(np.float32)
                G_sub[np.diag_indices(ease_max_items)] += ease_lambda
                B_sub = None
                try:
                    P_sub = np.linalg.inv(G_sub)
                    B_sub = -P_sub / np.diag(P_sub)[None, :]
                    np.fill_diagonal(B_sub, 0.0)
                except np.linalg.LinAlgError:
                    B_sub = None

                k_svd = min(gfcf_rank, n_u - 1, n_i - 1)
                Vt_gf = None
                s2_gf = None
                inv_sqrt_di = None
                if k_svd >= 4:
                    d_u = np.asarray(R.sum(axis=1)).ravel()
                    inv_sqrt_du = np.where(d_u > 0, 1.0 / np.sqrt(d_u + 1.0), 0.0).astype(np.float32)
                    inv_sqrt_di = np.where(d_i > 0, 1.0 / np.sqrt(d_i + 1.0), 0.0).astype(np.float32)
                    R_norm = (sp.diags(inv_sqrt_du) @ R @ sp.diags(inv_sqrt_di)).astype(np.float32)
                    _, s, Vt_gf = randomized_svd(
                        R_norm, n_components=k_svd, n_iter=2, random_state=2027
                    )
                    Vt_gf = Vt_gf.astype(np.float32)
                    s2_gf = (s.astype(np.float32) ** 2)[None, :]

                out_its, out_scs = results["ease"]
                for start in range(0, n_req_g, batch_size):
                    end = min(start + batch_size, n_req_g)
                    Q_b = Q[start:end]
                    S_b = np.zeros((end - start, n_i), dtype=np.float32)
                    if B_sub is not None:
                        S_b[:, top_cols] = np.maximum((Q_b[:, top_cols] @ B_sub).astype(np.float32), 0.0)
                    if Vt_gf is not None and inv_sqrt_di is not None and s2_gf is not None:
                        Q_norm = Q_b @ sp.diags(inv_sqrt_di)
                        proj = (Q_norm @ Vt_gf.T) * s2_gf
                        S_gf = (proj @ Vt_gf) * inv_sqrt_di[None, :]
                        S_b += 0.5 * np.maximum(S_gf, 0.0)
                    S_b *= col_fresh[None, :]

                    for b_i, r_idx in enumerate(req_indices[start:end]):
                        row_meta = req_rows[r_idx]
                        excl = blocked.get(row_meta["user_id"], set()) | {row_meta["anchor_item_id"]}
                        anc_info = loc_fresh_map.get(row_meta["anchor_item_id"])
                        scores_r = S_b[b_i]
                        if anc_info is not None:
                            scores_r[col_locs == anc_info[0]] *= 1.2
                        its, scs = _top_k_from_dense_row(scores_r, uniq_i, excl, top_k)
                        out_its[r_idx] = its
                        out_scs[r_idx] = scs

    print(
        f"[graph_cf_all] groups={len(req_by_group)} modes={list(results)} "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return results


def retrieve_graph_cf(
    split_dir: Path,
    req: pl.DataFrame,
    seeds_per_req: list[list[tuple[int, float]]],
    item_stats: pl.DataFrame,
    blocked: dict[int, set[int]],
    *,
    lookback_days: int = 14,
    top_k: int = 120,
    rp3_alpha: float = 1.0,
    rp3_beta: float = 0.6,
    ease_lambda: float = 200.0,
    ease_max_items: int = 800,
    gfcf_rank: int = 32,
    run_rp3: bool = True,
    run_ease: bool = True,
) -> tuple[
    list[list[int]],
    list[list[float]],
    list[list[int]],
    list[list[float]],
]:
    """Backward-compatible wrapper returning (rp3_items, rp3_scores, ease_items, ease_scores)."""
    res = retrieve_graph_cf_all(
        split_dir,
        req,
        seeds_per_req,
        item_stats,
        blocked,
        lookback_days=lookback_days,
        top_k=top_k,
        rp3_alpha=rp3_alpha,
        rp3_beta=rp3_beta,
        ease_lambda=ease_lambda,
        ease_max_items=ease_max_items,
        gfcf_rank=gfcf_rank,
        run_rp3=run_rp3,
        run_rp3_msg=False,
        run_rp3_multihop=False,
        run_rp3_anchor=False,
        run_ease=run_ease,
    )
    n_req = req.height
    empty = ([[] for _ in range(n_req)], [[] for _ in range(n_req)])
    rp3_its, rp3_scs = res.get("rp3", empty)
    ease_its, ease_scs = res.get("ease", empty)
    return rp3_its, rp3_scs, ease_its, ease_scs
