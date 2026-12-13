"""Build unified full-feature expanded LTR pools (Base 180 + Two-Tower + Session-based).

Every candidate (base and extra) gets the exact same ~124 features:
- 26 classic Stage-1 retriever scores/ranks (computed with expanded top_k=80/120/100)
- 16 new Two-Tower + Session-based + extended RRF features (scored for ALL candidates)
- 4 global SVD cosines + 4 I2V PPMI-SVD cosines
- ~53 granular user-item history, item stats, velocity, geography, anchor diffs (14d age clipped)
- 21 within-request normalizations across the entire expanded pool

Strict chronological discipline:
- train_m13 uses Two-Tower trained on [m14]
- train_m12 uses Two-Tower trained on [m14, m13]
- train_m11, train_m10 use Two-Tower trained on [m14, m13, m12]
- val_m9, dev1, dev2 use Two-Tower trained on [m14..m10]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
import torch
from growth_tower import F as TOWER_F
from growth_tower import Towers, contexts

from recsys.data import CACHE, DAY, GROUP, HOUR, MESSAGE, PAIR, ROOT, TIME, raw
from recsys.ltr.features import _RRF_K, _RRF_WEIGHTS, _list_to_score_rank
from recsys.ltr.train_gbdt import _clip_age_features
from recsys.retrieval import (
    build_or_load_item_stats,
    retrieve_covis_detailed,
    retrieve_fresh_pop,
    retrieve_global_embeddings,
    retrieve_graph_cf_all,
    retrieve_personal_and_seeds,
)

ART = ROOT / "artifacts"
DEST = ART / "round4/pool_cache"
KEYS = ["request_id", "item_id"]
Q, I, U, L = "request_id", "item_id", "user_id", "location_id"
EXTRA_CAP = 160


def split_dir(name: str) -> Path:
    if name in ("dev1", "dev2"):
        return CACHE / name
    if name in ("train_m13", "train_m12", "train_m11", "train_m10", "val_m9"):
        return ART / "train_splits" / name
    raise ValueError(f"Unsupported split: {name}")


def source_paths(name: str) -> tuple[Path, Path, Path, Path]:
    """Return (tower_model, tower_full_parquet, session_parquet, session_parts_dir)."""
    if name == "train_m13":
        t_dir = ART / "round4/sources/tower_m13"
        s_dir = ART / "round4/sources/sessions"
    elif name == "train_m12":
        t_dir = ART / "round4/sources/tower_m12"
        s_dir = ART / "round4/sources/sessions"
    elif name in ("train_m11", "train_m10"):
        t_dir = ART / "round2/days/tower"
        s_dir = ART / "round2/days/sessions"
    elif name in ("val_m9", "dev1", "dev2"):
        t_dir = ART / "growth/tower"
        s_dir = ART / "growth/sessions"
    else:
        raise ValueError(f"Unsupported split: {name}")
    return (
        t_dir / "model.pt",
        t_dir / f"full_{name}.parquet",
        s_dir / f"{name}.parquet",
        s_dir / f"{name}_parts",
    )


def compute_tower_for_all(
    sdir: Path,
    cache_dir: Path,
    req: pl.DataFrame,
    cand_req_idx: np.ndarray,
    cand_items: np.ndarray,
    item_stats: pl.DataFrame,
    tower_model_path: Path,
    cut: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Two-Tower score and 5 temporal SVD sims for EVERY candidate in the pool."""
    for fn in ("item_stats", "global_svd_emb"):
        meta = json.loads((cache_dir / f"{fn}.meta.json").read_text())
        assert meta["cutoff_us"] == cut

    with np.load(cache_dir / "global_svd_emb.npz") as z:
        svd_ids = z["item_ids"]
        svd_emb = z["embeddings"]

    def lookup(ids: np.ndarray) -> np.ndarray:
        ix = svd_ids.searchsorted(ids).clip(max=len(svd_ids) - 1)
        out = svd_emb[ix].astype(np.float32)
        out[svd_ids[ix] != ids] = 0.0
        return out

    req_q = req.with_row_index("q")
    user, seq = contexts(sdir, req_q, cut, lookup)

    uniq_items = np.unique(cand_items)
    st_sub = (
        item_stats.select(I, L, *TOWER_F)
        .join(pl.DataFrame({I: uniq_items}), on=I, how="semi")
        .sort(I)
    )
    st_ids = st_sub[I].to_numpy()
    st_vals = np.log1p(st_sub.select(TOWER_F).fill_null(0.0).to_numpy().astype(np.float32).clip(min=0.0)) / 3.0
    st_loc = st_sub[L].fill_null(-2).to_numpy()

    anc_loc = (
        req_q.select("q", "anchor_item_id")
        .join(item_stats.select(pl.col(I).alias("anchor_item_id"), L), on="anchor_item_id", how="left")
        .sort("q")[L]
        .fill_null(-1)
        .to_numpy()
    )

    model = Towers(hard=False).eval()
    model.load_state_dict(torch.load(tower_model_path, map_location="cpu"))

    n = len(cand_items)
    tower_sc = np.zeros(n, dtype=np.float32)
    tw_svd = np.zeros((n, 5), dtype=np.float32)
    chunk = 60_000
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            q_sub = cand_req_idx[s:e]
            it_sub = cand_items[s:e]
            ix = st_ids.searchsorted(it_sub).clip(max=len(st_ids) - 1)
            matched = st_ids[ix] == it_sub
            emb = lookup(it_sub)
            sim5 = np.einsum("nd,nkd->nk", emb, seq[q_sub], optimize=False).astype(np.float32)
            same_loc = np.where(matched, st_loc[ix] == anc_loc[q_sub], False).astype(np.float32)
            sim6 = np.column_stack([sim5, same_loc]).astype(np.float32)
            vals = np.where(matched[:, None], st_vals[ix], 0.0).astype(np.float32)
            item_feat = np.column_stack([vals, np.linalg.norm(emb, axis=1)]).astype(np.float32)
            sc = model(
                torch.from_numpy(user[q_sub]),
                torch.from_numpy(item_feat),
                torch.from_numpy(sim6),
            ).numpy()
            tower_sc[s:e] = sc
            tw_svd[s:e] = sim5

    return tower_sc, tw_svd


def compute_i2v_cosines(
    sdir: Path,
    cache_dir: Path,
    req: pl.DataFrame,
    cand_req_idx: np.ndarray,
    cand_items: np.ndarray,
    item_stats: pl.DataFrame,
    cut: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact dense I2V PPMI-SVD cosines for EVERY candidate in the pool."""
    i2v_path = cache_dir / "i2v_svd_emb.npz"
    if not i2v_path.exists():
        from recsys.ltr.features_v2 import build_or_load_i2v_svd_embeddings

        build_or_load_i2v_svd_embeddings(sdir, req)
    if not i2v_path.exists():
        n = len(cand_items)
        z = np.zeros(n, dtype=np.float32)
        return z, z.copy(), z.copy(), z.copy()

    with np.load(i2v_path) as d:
        i2v_ids = d["item_ids"]
        i2v_f32 = d["embeddings"].astype(np.float32)

    dim = i2v_f32.shape[1]
    n_req = req.height

    def lookup(ids: np.ndarray) -> np.ndarray:
        ix = i2v_ids.searchsorted(ids).clip(max=len(i2v_ids) - 1)
        out = i2v_f32[ix]
        out[i2v_ids[ix] != ids] = 0.0
        return out

    req_q = req.with_row_index("q")
    uh = (
        pl.read_parquet(sdir / "user_history.parquet")
        .select(U, I, "event_type", TIME)
        .filter(pl.col(TIME) <= cut)
        .join(item_stats.select(I, *GROUP), on=I, how="inner")
        .join(req_q.select("q", U, *GROUP), on=[U, *GROUP], how="inner")
        .sort(["q", TIME, I], descending=[False, True, False])
    )
    uh_recent = uh.group_by("q", maintain_order=True).head(20)
    q_arr = uh_recent["q"].to_numpy()
    it_arr = uh_recent[I].to_numpy()
    ev_arr = uh_recent["event_type"].to_numpy()
    hours_ago = np.maximum((cut - uh_recent[TIME].to_numpy()).astype(np.float64) / HOUR, 0.0)
    ev_w = np.where(ev_arr == MESSAGE, 4.0, np.where(ev_arr == "favorite", 2.5, 1.0))
    w_grp = (ev_w * np.exp(-hours_ago / 48.0)).astype(np.float32)
    vecs = lookup(it_arr)

    q_anc = lookup(req["anchor_item_id"].to_numpy())
    q_grp = np.zeros((n_req, dim), dtype=np.float32)
    np.add.at(q_grp, q_arr, vecs * w_grp[:, None])
    q_grp /= np.maximum(np.linalg.norm(q_grp, axis=1, keepdims=True), 1e-8)

    uh_last3 = uh_recent.group_by("q", maintain_order=True).head(3)
    q_last3 = np.zeros((n_req, dim), dtype=np.float32)
    np.add.at(q_last3, uh_last3["q"].to_numpy(), lookup(uh_last3[I].to_numpy()))
    q_last3 /= np.maximum(np.linalg.norm(q_last3, axis=1, keepdims=True), 1e-8)

    n = len(cand_items)
    c_anc = np.zeros(n, dtype=np.float32)
    c_grp = np.zeros(n, dtype=np.float32)
    c_last3 = np.zeros(n, dtype=np.float32)
    in_voc = np.zeros(n, dtype=np.float32)

    ix = i2v_ids.searchsorted(cand_items).clip(max=len(i2v_ids) - 1)
    valid = i2v_ids[ix] == cand_items
    in_voc[valid] = 1.0
    v_idx = np.flatnonzero(valid)
    chunk = 400_000
    for s in range(0, len(v_idx), chunk):
        e = min(s + chunk, len(v_idx))
        pos = v_idx[s:e]
        ev = i2v_f32[ix[pos]]
        rq = cand_req_idx[pos]
        c_anc[pos] = np.einsum("ij,ij->i", ev, q_anc[rq])
        c_grp[pos] = np.einsum("ij,ij->i", ev, q_grp[rq])
        c_last3[pos] = np.einsum("ij,ij->i", ev, q_last3[rq])

    return c_anc, c_grp, c_last3, in_voc


def future_view_pairs(sdir: Path, req: pl.DataFrame, cut: int) -> pl.DataFrame:
    return (
        pl.scan_parquet(raw("history"))
        .filter(
            (pl.col(TIME) > cut)
            & (pl.col(TIME) <= cut + DAY)
            & (pl.col("event_type") == "view")
        )
        .select(U, I)
        .join(req.lazy().select(U).unique(), on=U, how="semi")
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("viewed"))
        .collect(engine="streaming")
    )


def build_split(split: str, *, force: bool = False) -> Path:
    out_path = DEST / f"{split}.parquet"
    if out_path.exists() and not force:
        print(f"[r4_build_pool] {out_path} already exists, skipping.", flush=True)
        return out_path

    t0 = time.perf_counter()
    sdir = split_dir(split)
    manifest = json.loads((sdir / "manifest.json").read_text())
    cut = int(manifest["cutoff_us"])
    cache_dir = ART / "cache" / manifest["signature"]["split"]
    tower_model, tower_full_path, sess_path, sess_parts_dir = source_paths(split)

    # Positive request cohort (identical to growth / round2 / round3)
    targets = pl.read_parquet(sdir / "targets.parquet").select(KEYS).unique()
    raw_req = pl.read_parquet(sdir / "requests.parquet").join(
        targets.select(Q).unique(), on=Q, how="semi"
    )
    # Preserve original session rid ordering before sorting by request_id
    sess_rid_map = raw_req.with_row_index("sess_rid").select(Q, "sess_rid")
    req = raw_req.sort(Q)
    n_req = req.height
    print(f"[r4_build_pool] {split}: positive_requests={n_req}", flush=True)

    blocked: dict[int, set[int]] = defaultdict(set)
    for u, it in pl.read_parquet(sdir / "blocked.parquet").iter_rows():
        blocked[int(u)].add(int(it))

    item_stats = build_or_load_item_stats(sdir)

    # Run classic Stage-1 retrievers with expanded top_k so extras also get classic scores!
    pop_its, pop_scs = retrieve_fresh_pop(req, item_stats, blocked, top_k=80, loc_boost=1.5)
    pers_its, pers_scs, seeds = retrieve_personal_and_seeds(
        sdir, req, item_stats, blocked, top_k=80
    )
    cov_its, cov_scs, cov_comp = retrieve_covis_detailed(
        sdir, req, seeds, item_stats, blocked, top_k=120
    )
    gcf = retrieve_graph_cf_all(
        sdir,
        req,
        seeds,
        item_stats,
        blocked,
        top_k=120,
        run_rp3=True,
        run_rp3_msg=True,
        run_rp3_multihop=True,
        run_rp3_anchor=True,
        run_ease=True,
    )
    emb_its, emb_scs, emb_f32, item_to_row, (q_anc, q_grp, q_glob) = (
        retrieve_global_embeddings(sdir, req, item_stats, blocked, top_k=100)
    )
    rp3_its, rp3_scs = gcf["rp3"]
    rp3_msg_its, rp3_msg_scs = gcf["rp3_msg"]
    rp3_multi_its, rp3_multi_scs = gcf["rp3_multihop"]
    rp3_anc_its, rp3_anc_scs = gcf["rp3_anchor"]
    ease_its, ease_scs = gcf["ease"]
    print(
        f"[r4_build_pool] {split}: classic retrievers finished in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Load exact base 180 pool keys so 100% of original candidates are retained
    base_keys = (
        pl.scan_parquet(ART / f"ltr_cache/{split}.parquet")
        .select(KEYS)
        .join(req.lazy().select(Q), on=Q, how="semi")
        .collect(engine="streaming")
    )
    base_by_q: dict[str, list[int]] = defaultdict(list)
    for q_id, it in base_keys.iter_rows():
        base_by_q[q_id].append(int(it))

    # Load Two-Tower top-200 & Session-based top-200 per request
    tw_df = (
        pl.read_parquet(tower_full_path)
        .join(req.select(Q), on=Q, how="semi")
        .sort([Q, "score", I], descending=[False, True, False])
        .with_columns(tw_rank=pl.col(I).cum_count().over(Q))
    )
    tw_by_q: dict[str, dict[int, tuple[float, int]]] = defaultdict(dict)
    for q_id, it, sc, rk in tw_df.select(Q, I, "score", "tw_rank").iter_rows():
        tw_by_q[q_id][int(it)] = (float(sc), int(rk) - 1)

    ss_df = (
        pl.read_parquet(sess_path)
        .join(req.select(Q), on=Q, how="semi")
        .sort([Q, "score", I], descending=[False, True, False])
        .with_columns(ss_rank=pl.col(I).cum_count().over(Q))
    )
    ss_by_q: dict[str, dict[int, tuple[float, int]]] = defaultdict(dict)
    for q_id, it, sc, rk in ss_df.select(Q, I, "score", "ss_rank").iter_rows():
        ss_by_q[q_id][int(it)] = (float(sc), int(rk) - 1)

    req_ids = req[Q].to_list()
    req_users = req[U].to_list()
    req_anchors = req["anchor_item_id"].to_list()
    req_anc_ts = req["anchor_view_offset_us"].to_list()
    req_cats = req["microcat_id"].to_list()
    req_regs = req["region_id"].to_list()

    c_req_idx: list[int] = []
    c_item: list[int] = []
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
    f_tw_ir: list[float] = []
    f_ss_ir: list[float] = []
    f_n_hits: list[float] = []
    f_rrf_sc: list[float] = []
    f_rrf_ir: list[float] = []
    f_best_ir: list[float] = []
    f_n_hits_ext: list[float] = []
    f_rrf_ext: list[float] = []
    f_best_ir_ext: list[float] = []

    for r_idx in range(n_req):
        q_id = req_ids[r_idx]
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
        m_pop = _list_to_score_rank(pop_its[r_idx], pop_scs[r_idx])
        m_tw = tw_by_q.get(q_id, {})
        m_ss = ss_by_q.get(q_id, {})
        c_dict = cov_comp[r_idx]

        # Base 180 items
        base_set: set[int] = set()
        kept: list[int] = []
        for it in base_by_q.get(q_id, []):
            if it not in excl and it not in base_set:
                base_set.add(it)
                kept.append(it)

        # Extra items from Two-Tower + Session-based ranked by RRF(tw, ss), capped at EXTRA_CAP
        extra_union = (set(m_tw) | set(m_ss)) - base_set - excl
        if extra_union:
            scored_extras: list[tuple[float, int]] = []
            for it in extra_union:
                s_val = 0.0
                e_tw = m_tw.get(it)
                if e_tw is not None:
                    s_val += 1.0 / (_RRF_K + e_tw[1] + 1.0)
                e_ss = m_ss.get(it)
                if e_ss is not None:
                    s_val += 1.0 / (_RRF_K + e_ss[1] + 1.0)
                scored_extras.append((s_val, it))
            scored_extras.sort(key=lambda x: (-x[0], x[1]))
            for _, it in scored_extras[:EXTRA_CAP]:
                kept.append(it)

        if not kept:
            continue

        # Compute classic RRF and extended RRF for every kept item
        rrf_map: dict[int, float] = {}
        rrf_ext_map: dict[int, float] = {}
        for it in kept:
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
                (m_pop, _RRF_WEIGHTS["pop"]),
            ):
                entry = m.get(it)
                if entry is not None:
                    rrf += w / (_RRF_K + entry[1] + 1.0)
            rrf_ext = rrf
            e_tw = m_tw.get(it)
            if e_tw is not None:
                rrf_ext += 1.0 / (_RRF_K + e_tw[1] + 1.0)
            e_ss = m_ss.get(it)
            if e_ss is not None:
                rrf_ext += 1.0 / (_RRF_K + e_ss[1] + 1.0)
            rrf_map[it] = rrf
            rrf_ext_map[it] = rrf_ext

        kept.sort(key=lambda it: (-rrf_ext_map[it], it))

        for rrf_rank, it in enumerate(kept):
            c_req_idx.append(r_idx)
            c_item.append(it)

            hits = 0
            best_ir = 0.0

            def _ext(m: dict[int, tuple[float, int]], item_key: int = it) -> tuple[float, float]:
                nonlocal hits, best_ir
                e = m.get(item_key)
                if e is None:
                    return 0.0, 0.0
                hits += 1
                ir = 1.0 / (e[1] + 1.0)
                best_ir = max(best_ir, ir)
                return e[0], ir

            sc, ir = _ext(m_pers)
            f_pers_sc.append(sc)
            f_pers_ir.append(ir)

            sc, ir = _ext(m_cov)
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

            sc, ir = _ext(m_rp3)
            f_rp3_sc.append(sc)
            f_rp3_ir.append(ir)
            sc, ir = _ext(m_rp3m)
            f_rp3m_sc.append(sc)
            f_rp3m_ir.append(ir)
            sc, ir = _ext(m_rp3mu)
            f_rp3mu_sc.append(sc)
            f_rp3mu_ir.append(ir)
            sc, ir = _ext(m_rp3a)
            f_rp3a_sc.append(sc)
            f_rp3a_ir.append(ir)
            sc, ir = _ext(m_ease)
            f_ease_sc.append(sc)
            f_ease_ir.append(ir)
            sc, ir = _ext(m_emb)
            f_emb_sc.append(sc)
            f_emb_ir.append(ir)
            sc, ir = _ext(m_pop)
            f_pop_sc.append(sc)
            f_pop_ir.append(ir)

            hits_classic = hits
            best_ir_classic = best_ir
            e_tw = m_tw.get(it)
            tw_ir = 1.0 / (e_tw[1] + 1.0) if e_tw is not None else 0.0
            e_ss = m_ss.get(it)
            ss_ir = 1.0 / (e_ss[1] + 1.0) if e_ss is not None else 0.0
            f_tw_ir.append(tw_ir)
            f_ss_ir.append(ss_ir)

            f_n_hits.append(float(hits_classic))
            f_rrf_sc.append(rrf_map[it])
            f_rrf_ir.append(1.0 / (rrf_rank + 1.0))
            f_best_ir.append(best_ir_classic)
            f_n_hits_ext.append(float(hits_classic + (1 if tw_ir > 0 else 0) + (1 if ss_ir > 0 else 0)))
            f_rrf_ext.append(rrf_ext_map[it])
            f_best_ir_ext.append(max(best_ir_classic, tw_ir, ss_ir))

    del pop_its, pop_scs, pers_its, pers_scs, seeds, cov_its, cov_scs, cov_comp, gcf
    del rp3_its, rp3_scs, rp3_msg_its, rp3_msg_scs, rp3_multi_its, rp3_multi_scs
    del rp3_anc_its, rp3_anc_scs, ease_its, ease_scs, emb_its, emb_scs
    del base_keys, base_by_q, tw_df, tw_by_q, ss_by_q
    gc.collect()

    n_rows = len(c_item)
    req_idx_np = np.asarray(c_req_idx, dtype=np.int32)
    cand_item_np = np.asarray(c_item, dtype=np.int32)

    # Exact dense global SVD cosines for ALL candidates
    cos_anc = np.zeros(n_rows, dtype=np.float32)
    cos_grp = np.zeros(n_rows, dtype=np.float32)
    cos_glob = np.zeros(n_rows, dtype=np.float32)
    in_emb = np.zeros(n_rows, dtype=np.float32)
    emb_rows = np.fromiter(
        (item_to_row.get(int(it), -1) for it in cand_item_np), dtype=np.int32, count=n_rows
    )
    valid_mask = emb_rows >= 0
    if valid_mask.any():
        in_emb[valid_mask] = 1.0
        v_rows = emb_rows[valid_mask]
        v_reqs = req_idx_np[valid_mask]
        v_idx = np.flatnonzero(valid_mask)
        for s in range(0, len(v_idx), 400_000):
            e = min(s + 400_000, len(v_idx))
            pos = v_idx[s:e]
            e_vecs = emb_f32[v_rows[s:e]]
            r_sub = v_reqs[s:e]
            cos_anc[pos] = np.einsum("ij,ij->i", e_vecs, q_anc[r_sub])
            cos_grp[pos] = np.einsum("ij,ij->i", e_vecs, q_grp[r_sub])
            cos_glob[pos] = np.einsum("ij,ij->i", e_vecs, q_glob[r_sub])
    del emb_f32, q_anc, q_grp, q_glob, item_to_row, emb_rows, valid_mask
    gc.collect()

    # Exact Two-Tower scores + 5 temporal SVD sims for ALL candidates
    tower_sc, tw_svd = compute_tower_for_all(
        sdir, cache_dir, req, req_idx_np, cand_item_np, item_stats, tower_model, cut
    )
    gc.collect()

    # Exact I2V PPMI-SVD cosines for ALL candidates
    i2v_anc, i2v_grp, i2v_last3, i2v_in = compute_i2v_cosines(
        sdir, cache_dir, req, req_idx_np, cand_item_np, item_stats, cut
    )
    gc.collect()

    cand_df = pl.DataFrame(
        {
            Q: pl.Series([req_ids[i] for i in c_req_idx], dtype=pl.String),
            U: pl.Series([req_users[i] for i in c_req_idx], dtype=pl.Int32),
            "anchor_item_id": pl.Series([req_anchors[i] for i in c_req_idx], dtype=pl.Int32),
            "anchor_view_offset_us": pl.Series([req_anc_ts[i] for i in c_req_idx], dtype=pl.Int64),
            "microcat_id": pl.Series([req_cats[i] for i in c_req_idx], dtype=pl.Int32),
            "region_id": pl.Series([req_regs[i] for i in c_req_idx], dtype=pl.Int32),
            I: pl.Series(cand_item_np, dtype=pl.Int32),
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
            "tower_ir": pl.Series(f_tw_ir, dtype=pl.Float32),
            "sess_ir": pl.Series(f_ss_ir, dtype=pl.Float32),
            "n_hits": pl.Series(f_n_hits, dtype=pl.Float32),
            "rrf_sc": pl.Series(f_rrf_sc, dtype=pl.Float32),
            "rrf_ir": pl.Series(f_rrf_ir, dtype=pl.Float32),
            "best_ir": pl.Series(f_best_ir, dtype=pl.Float32),
            "n_hits_ext": pl.Series(f_n_hits_ext, dtype=pl.Float32),
            "rrf_ext": pl.Series(f_rrf_ext, dtype=pl.Float32),
            "best_ir_ext": pl.Series(f_best_ir_ext, dtype=pl.Float32),
            "cos_anc": pl.Series(cos_anc, dtype=pl.Float32),
            "cos_grp": pl.Series(cos_grp, dtype=pl.Float32),
            "cos_glob": pl.Series(cos_glob, dtype=pl.Float32),
            "in_emb": pl.Series(in_emb, dtype=pl.Float32),
            "tower_sc": pl.Series(tower_sc, dtype=pl.Float32),
            "tw_svd_0": pl.Series(tw_svd[:, 0], dtype=pl.Float32),
            "tw_svd_1": pl.Series(tw_svd[:, 1], dtype=pl.Float32),
            "tw_svd_2": pl.Series(tw_svd[:, 2], dtype=pl.Float32),
            "tw_svd_3": pl.Series(tw_svd[:, 3], dtype=pl.Float32),
            "tw_svd_4": pl.Series(tw_svd[:, 4], dtype=pl.Float32),
            "i2v_cos_anc": pl.Series(i2v_anc, dtype=pl.Float32),
            "i2v_cos_grp": pl.Series(i2v_grp, dtype=pl.Float32),
            "i2v_cos_last3": pl.Series(i2v_last3, dtype=pl.Float32),
            "i2v_in_vocab": pl.Series(i2v_in, dtype=pl.Float32),
        }
    )
    del c_req_idx, c_item, cos_anc, cos_grp, cos_glob, in_emb, tower_sc, tw_svd
    del i2v_anc, i2v_grp, i2v_last3, i2v_in
    gc.collect()

    # Join full session graph signals (from parts covering ALL session-linked items + top-200 geo/local/score)
    sess_parts = (
        pl.scan_parquet(sess_parts_dir / "*.parquet")
        .group_by("rid", I)
        .agg(
            pl.col("sess_knn").cast(pl.Float64).sum().cast(pl.Float32),
            pl.col("sess_next").cast(pl.Float64).sum().cast(pl.Float32),
            pl.col("sess_msg").cast(pl.Float64).sum().cast(pl.Float32),
        )
        .join(sess_rid_map.lazy(), left_on="rid", right_on="sess_rid", how="inner")
        .select(Q, I, "sess_knn", "sess_next", "sess_msg")
    )
    ss_extra = ss_df.select(
        Q,
        I,
        pl.col("score").cast(pl.Float32).alias("sess_score"),
        pl.col("sess_geo").cast(pl.Float32),
        pl.col("sess_local").cast(pl.Float32),
    )

    # Granular User-Item Personal History & Item Stats (identical to src/recsys/ltr/features.py)
    uh = pl.read_parquet(sdir / "user_history.parquet").select(U, I, "event_type", TIME)
    uh_cat = uh.join(item_stats.select(I, *GROUP, L), on=I, how="inner")

    t1h = cut - HOUR
    t6h = cut - 6 * HOUR
    t24h = cut - 24 * HOUR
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
    u_tot = uh.group_by(U).agg(pl.len().cast(pl.Float32).alias("u_total_events"))
    ug_stats = uh_cat.group_by([U, *GROUP]).agg(
        (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("ug_views"),
        (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("ug_favs"),
        (pl.col("event_type") == MESSAGE).sum().cast(pl.Float32).alias("ug_msgs"),
        pl.col(I).n_unique().cast(pl.Float32).alias("ug_n_uniq"),
    )
    ui_grp_rank = (
        uh_cat.filter(pl.col("event_type") != MESSAGE)
        .group_by([U, *GROUP, I])
        .agg(pl.col(TIME).max().alias("_max_t"))
        .with_columns(
            ui_rec_rank_grp=pl.col("_max_t")
            .rank(method="min", descending=True)
            .over([U, *GROUP])
            .cast(pl.Float32)
        )
        .select(U, *GROUP, I, "ui_rec_rank_grp")
    )
    u_loc_aff = (
        uh_cat.group_by([U, L])
        .agg(pl.len().cast(pl.Float32).alias("_uloc_n"))
        .join(u_tot, on=U)
        .with_columns((pl.col("_uloc_n") / (pl.col("u_total_events") + 1.0)).alias("u_loc_aff"))
        .select(U, L, "u_loc_aff")
    )

    req_groups = req.select(GROUP).unique()
    cat_g = item_stats.join(req_groups, on=GROUP, how="semi")
    grp_agg = cat_g.group_by(GROUP).agg(
        pl.len().cast(pl.Float32).log1p().alias("grp_n_items_log"),
        pl.col("conv_rate").mean().cast(pl.Float32).alias("grp_mean_conv"),
        pl.col("views_14d").sum().cast(pl.Float32).alias("_grp_v14"),
    )
    loc_share = (
        cat_g.group_by([*GROUP, L])
        .agg(pl.len().cast(pl.Float32).alias("_loc_n"))
        .join(cat_g.group_by(GROUP).agg(pl.len().cast(pl.Float32).alias("_grp_n")), on=GROUP)
        .with_columns((pl.col("_loc_n") / (pl.col("_grp_n") + 1.0)).alias("cand_loc_share"))
        .select(*GROUP, L, "cand_loc_share")
    )
    cand_st_cols = [
        I, L, "views", "views_6h", "views_24h", "views_72h", "views_7d", "views_14d",
        "favs_24h", "favs_7d", "favs_14d", "msgs_24h", "msgs_7d", "msgs_14d",
        "uniq_users_24h", "uniq_users_14d", "recency_hours", "age_hours",
        "conv_rate", "fav_rate", "fresh_score",
    ]
    anc_st = cat_g.select(
        pl.col(I).alias("anchor_item_id"),
        pl.col(L).alias("anc_loc"),
        pl.col("views").cast(pl.Float32).alias("anc_views"),
        pl.col("recency_hours").cast(pl.Float32).alias("anc_rec_h"),
        pl.col("age_hours").cast(pl.Float32).alias("anc_age_h"),
        pl.col("conv_rate").cast(pl.Float32).alias("anc_conv"),
    )

    feat_df = (
        cand_df.lazy()
        .join(sess_parts, on=KEYS, how="left")
        .join(ss_extra.lazy(), on=KEYS, how="left")
        .join(cat_g.select(cand_st_cols).lazy(), on=I, how="left")
        .join(anc_st.lazy(), on="anchor_item_id", how="left")
        .join(ui_hist.lazy(), on=PAIR, how="left")
        .join(ui_grp_rank.lazy(), on=[U, *GROUP, I], how="left")
        .join(u_tot.lazy(), on=U, how="left")
        .join(ug_stats.lazy(), on=[U, *GROUP], how="left")
        .join(u_loc_aff.lazy(), on=[U, L], how="left")
        .join(grp_agg.lazy(), on=GROUP, how="left")
        .join(loc_share.lazy(), on=[*GROUP, L], how="left")
        .with_columns(
            sess_knn=pl.col("sess_knn").fill_null(0.0),
            sess_next=pl.col("sess_next").fill_null(0.0),
            sess_msg=pl.col("sess_msg").fill_null(0.0),
            sess_score=pl.col("sess_score").fill_null(0.0),
            sess_geo=pl.col("sess_geo").fill_null(0.0),
            sess_local=pl.col("sess_local").fill_null(0.0),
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
            .then(((cut - pl.col("ui_last_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .otherwise(9999.0)
            .cast(pl.Float32),
            ui_hours_since_first=pl.when(pl.col("ui_first_t").is_not_null())
            .then(((cut - pl.col("ui_first_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
            .otherwise(9999.0)
            .cast(pl.Float32),
            ui_hours_since_fav=pl.when(pl.col("ui_last_fav_t").is_not_null())
            .then(((cut - pl.col("ui_last_fav_t")).cast(pl.Float64) / HOUR).clip(lower_bound=0.0))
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
            same_location=(pl.col(L) == pl.col("anc_loc")).fill_null(False).cast(pl.Float32),
            anchor_hours_ago=((cut - pl.col("anchor_view_offset_us")).cast(pl.Float64) / HOUR).cast(pl.Float32),
        )
        .with_columns(
            graph_affinity=(
                (pl.col("sess_knn") + 2.0 * pl.col("sess_next") + 3.0 * pl.col("sess_msg"))
                / (pl.col("uniq_users_14d") + 3.0).pow(0.4)
            ).cast(pl.Float32),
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

    norm_cols = [
        "pers_sc", "rrf_sc", "rrf_ext", "rp3_sc", "rp3m_sc",
        "cov_sc", "cos_anc", "fresh_score", "tower_sc", "graph_affinity",
    ]
    norm_exprs = [pl.col("is_seen").sum().over(Q).cast(pl.Float32).alias("req_n_seen_cands")]
    for c in norm_cols:
        norm_exprs.append(
            (
                (pl.col(c) - pl.col(c).mean().over(Q))
                / (pl.col(c).std().over(Q).fill_null(0.0) + 1e-5)
            )
            .cast(pl.Float32)
            .alias(f"{c}_req_z")
        )
        norm_exprs.append(
            (pl.col(c) / (pl.col(c).max().over(Q).fill_null(0.0) + 1e-5))
            .cast(pl.Float32)
            .alias(f"{c}_req_rmax")
        )

    drop_raw = [
        U, "anchor_item_id", "anchor_view_offset_us", "microcat_id", "region_id",
        L, "views", "anc_loc", "anc_views", "anc_rec_h", "anc_age_h", "anc_conv",
        "ui_last_t", "ui_first_t", "ui_last_fav_t", "_grp_v14",
    ]
    feat_df = feat_df.with_columns(norm_exprs)

    if not split.startswith("dev"):
        views = future_view_pairs(sdir, req, cut)
        feat_df = (
            feat_df.join(
                targets.with_columns(pl.lit(1, dtype=pl.Int8).alias("label")).lazy(),
                on=KEYS,
                how="left",
            )
            .join(views.lazy(), on=[U, I], how="left")
            .with_columns(
                pl.col("label").fill_null(0).cast(pl.Int8),
                pl.col("viewed").fill_null(0).cast(pl.Int8),
            )
        )

    out_df = feat_df.drop(drop_raw).collect(engine="streaming")
    out_df = _clip_age_features(out_df)
    f_cols = [
        c for c, dt in zip(out_df.columns, out_df.dtypes)
        if c not in (Q, I, "label", "viewed") and dt.is_float()
    ]
    out_df = (
        out_df.with_columns([pl.col(c).fill_nan(0.0).fill_null(0.0) for c in f_cols])
        .sort(KEYS)
    )

    DEST.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(out_path)
    hits = (
        out_df.filter(pl.col("label") == 1).height
        if "label" in out_df.columns
        else out_df.join(targets, on=KEYS, how="semi").height
    )
    print(
        f"[r4_build_pool] saved {split}: rows={out_df.height} ({out_df.height / n_req:.1f}/q) "
        f"features={len(f_cols)} target_hits={hits}/{targets.height} ({hits / targets.height:.4f}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "splits",
        nargs="*",
        default=["dev1", "dev2", "val_m9", "train_m10", "train_m11", "train_m12", "train_m13"],
    )
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    for s in args.splits:
        build_split(s, force=args.force)
        gc.collect()


if __name__ == "__main__":
    main()
