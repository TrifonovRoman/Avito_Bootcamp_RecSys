"""5-Fold User-Grouped Cross-Validated Level-2 Meta-Stacker & Stage-2B Top-40 Fine-Reranker."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import CACHE, ROOT
from .neural_rerank import fit_scaler, listnet_bce_loss, transform_features
from .train_gbdt import (
    MODELS_DIR,
    PREDS_DIR,
    VAL_SLICE,
    _eval_ndcg10_df,
    _save_cand_preds,
)

torch.set_num_threads(4)

CACHE_320 = ROOT / "artifacts/ltr_cache_320"

POOL320_MODELS = [
    "lgbm_lambdarank_pool320",
    "lgbm_binary_pool320",
    "lgbm_extratrees_pool320",
    "xgb_rank_ndcg_pool320",
    "catboost_logloss_pool320",
    "setrank_transformer_pool320",
    "dcnv2_listnet_pool320",
]

V2_AND_SEQ_MODELS = [
    "lgbm_lambdarank_v2",
    "lgbm_lambdarank_v2_bag3",
    "lgbm_binary_v2",
    "setrank_v2",
    "setrank_v2_ep12",
    "dcnv2_v2",
    "seq_hstu",
]

ALL_L1_MODELS = POOL320_MODELS + V2_AND_SEQ_MODELS

TOP40_BEHAV_COLS = [
    "is_seen",
    "ui_n_views",
    "ui_n_favs",
    "is_repeat_view",
    "fav_x_repeat",
    "ui_hours_since_last",
    "ui_view_span_h",
    "same_location",
    "u_loc_aff",
    "recency_hours",
    "conv_rate",
    "vel_24h_7d",
    "cos_anc",
    "cos_glob",
    "cos_grp",
    "rp3_sc",
    "rp3m_sc",
    "cov_msg",
    "fresh_score",
    "rrf_sc",
]


def _load_aligned_split(split_name: str, include_label: bool = False) -> dict[str, object]:
    """Load pool320 candidates aligned with all 13 L1 model scores + behavioral features."""
    t0 = time.perf_counter()
    split_dir = (CACHE / split_name) if split_name in ("dev1", "dev2") else (ROOT / "artifacts/train_splits" / split_name)
    req = pl.read_parquet(split_dir / "requests.parquet").select("request_id", "user_id")

    cols = ["request_id", "item_id"] + TOP40_BEHAV_COLS + (["label"] if include_label else [])
    base = (
        pl.read_parquet(CACHE_320 / f"{split_name}.parquet", columns=cols)
        .sort("request_id", maintain_order=True)
        .join(req, on="request_id", how="left")
    )

    n_rows = base.height
    req_arr = base["request_id"].to_numpy()
    _, first_idx, counts = np.unique(req_arr, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    starts = first_idx[order]
    lens = counts[order]

    n_models = len(ALL_L1_MODELS)
    z_mat = np.zeros((n_rows, n_models), dtype=np.float32)
    p_mat = np.zeros((n_rows, n_models), dtype=np.float32)
    ir_mat = np.zeros((n_rows, n_models), dtype=np.float32)

    keys = base.select("request_id", "item_id")
    for m_idx, m_name in enumerate(ALL_L1_MODELS):
        p_path = PREDS_DIR / m_name / f"{split_name}.parquet"
        if not p_path.exists():
            continue
        pm = pl.read_parquet(p_path)
        joined = keys.join(pm, on=["request_id", "item_id"], how="left")
        # For models trained on pool180, fill missing tail items with per-request min - 0.5
        joined = joined.with_columns(
            _min_sc=pl.col("score").min().over("request_id").fill_null(0.0)
        ).with_columns(
            _sc=pl.when(pl.col("score").is_not_null())
            .then(pl.col("score"))
            .otherwise(pl.col("_min_sc") - 0.5)
            .cast(pl.Float64)
        )
        sc_raw = joined["_sc"].to_numpy()

        # Compute per-request z-score, softmax prob, and reciprocal rank cleanly
        z_col = np.zeros(n_rows, dtype=np.float32)
        p_col = np.zeros(n_rows, dtype=np.float32)
        ir_col = np.zeros(n_rows, dtype=np.float32)
        for s, ln in zip(starts, lens):
            e = s + ln
            v = sc_raw[s:e]
            mu = float(v.mean())
            sd = float(v.std()) + 1e-6
            zv = (v - mu) / sd
            z_col[s:e] = zv
            # Temperature=1.0 softmax over z
            ez = np.exp(np.clip(zv - zv.max(), -20.0, 0.0))
            p_col[s:e] = ez / (ez.sum() + 1e-8)
            ranks = np.argsort(np.argsort(-v, kind="mergesort"))
            ir_col[s:e] = 1.0 / (ranks.astype(np.float32) + 10.0)

        z_mat[:, m_idx] = z_col
        p_mat[:, m_idx] = p_col
        ir_mat[:, m_idx] = ir_col

    std_models = z_mat.std(axis=1, keepdims=True)
    is_seen = base["is_seen"].to_numpy().astype(np.float32)[:, None]
    same_loc = base["same_location"].to_numpy().astype(np.float32)[:, None]

    meta_X = np.hstack([z_mat, p_mat, ir_mat, is_seen, same_loc, std_models]).astype(np.float32)
    behav_X = base.select(TOP40_BEHAV_COLS).to_numpy().astype(np.float32)

    out = {
        "keys": base.select("request_id", "item_id", "user_id", *(["label"] if include_label else [])),
        "starts": starts,
        "lens": lens,
        "meta_X": meta_X,
        "z_mat": z_mat,
        "behav_X": behav_X,
        "is_seen": is_seen.ravel(),
        "y": base["label"].to_numpy().astype(np.float32) if include_label else None,
    }
    print(f"[stacking] aligned {split_name} rows={n_rows} queries={len(starts)} in {time.perf_counter() - t0:.2f}s", flush=True)
    return out


class MetaListNetLinear(nn.Module):
    """Compact L2-regularized ListNet linear meta-ranker over multi-family L1 scores."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1, bias=False)
        # Initialize equally across z-scores of all models
        with torch.no_grad():
            self.linear.weight.zero_()
            n_m = len(ALL_L1_MODELS)
            self.linear.weight[0, :n_m] = 1.0 / n_m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class Top40ResidualSetRank(nn.Module):
    """Focused Top-40 Cross-Candidate Self-Attention Transformer with residual correction over Stage-2A meta score."""

    def __init__(self, in_dim: int, d_model: int = 96, nhead: int = 4, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 48),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(0.3))

    def forward(self, x: torch.Tensor, base_z: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h0 = self.proj(x)
        h = self.encoder(h0, src_key_padding_mask=~valid_mask)
        delta = self.head(h + h0).squeeze(-1)
        return base_z + self.alpha * delta


def _make_user_folds(keys: pl.DataFrame, starts: np.ndarray, lens: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Assign each query a fold 0..n_folds-1 deterministically grouped by user_id."""
    users = keys["user_id"].to_numpy()[starts]
    # Hash user_id % n_folds for clean user-grouped CV
    folds = (np.abs(users.astype(np.int64) * 2654435761) % n_folds).astype(np.int32)
    return folds


def _collate_2d(
    items: list[tuple[np.ndarray, np.ndarray | None]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    bsz = len(items)
    max_L = max(x.shape[0] for x, _ in items)
    dim = items[0][0].shape[1]
    X_pad = np.zeros((bsz, max_L, dim), dtype=np.float32)
    mask = np.zeros((bsz, max_L), dtype=bool)
    has_y = items[0][1] is not None
    y_pad = np.zeros((bsz, max_L), dtype=np.float32) if has_y else None
    for i, (x, y) in enumerate(items):
        ln = x.shape[0]
        X_pad[i, :ln] = x
        mask[i, :ln] = True
        if has_y and y is not None and y_pad is not None:
            y_pad[i, :ln] = y
    return (
        torch.from_numpy(X_pad),
        torch.from_numpy(mask),
        torch.from_numpy(y_pad) if y_pad is not None else None,
    )


def run_stacking_pipeline(suffix: str = "") -> dict[str, object]:
    """Train 5-fold user-grouped meta_listnet_stacker & stage2b_top40_setrank on val_m9,
    tune final_grand_ensemble strictly on 5-fold OOF val_m9, and save dev1/dev2 predictions.
    """
    t0 = time.perf_counter()
    torch.manual_seed(2027)
    rng = np.random.default_rng(2027)

    name_meta = f"meta_listnet_stacker{suffix}"
    name_top40 = f"stage2b_top40_setrank{suffix}"
    name_final = f"final_grand_ensemble{suffix}"

    val_data = _load_aligned_split(VAL_SLICE, include_label=True)
    dev1_data = _load_aligned_split("dev1", include_label=False)
    dev2_data = _load_aligned_split("dev2", include_label=False)

    val_keys: pl.DataFrame = val_data["keys"]  # type: ignore
    val_starts: np.ndarray = val_data["starts"]  # type: ignore
    val_lens: np.ndarray = val_data["lens"]  # type: ignore
    val_meta_X: np.ndarray = val_data["meta_X"]  # type: ignore
    val_y: np.ndarray = val_data["y"]  # type: ignore
    val_split_dir = ROOT / "artifacts/train_splits" / VAL_SLICE

    folds = _make_user_folds(val_keys, val_starts, val_lens, n_folds=5)
    n_queries_val = len(val_starts)
    in_meta_dim = val_meta_X.shape[1]

    # 1) 5-Fold CV MetaListNetLinear
    oof_meta_scores = np.zeros(val_keys.height, dtype=np.float32)
    dev1_meta_scores = np.zeros(dev1_data["keys"].height, dtype=np.float32)  # type: ignore
    dev2_meta_scores = np.zeros(dev2_data["keys"].height, dtype=np.float32)  # type: ignore

    val_q_list = [(val_meta_X[s : s + ln], val_y[s : s + ln]) for s, ln in zip(val_starts, val_lens)]
    d1_q_list = [
        (dev1_data["meta_X"][s : s + ln], None)  # type: ignore
        for s, ln in zip(dev1_data["starts"], dev1_data["lens"])  # type: ignore
    ]
    d2_q_list = [
        (dev2_data["meta_X"][s : s + ln], None)  # type: ignore
        for s, ln in zip(dev2_data["starts"], dev2_data["lens"])  # type: ignore
    ]

    for fold in range(5):
        tr_idx = [i for i in range(n_queries_val) if folds[i] != fold and val_q_list[i][1].sum() > 0]
        va_idx = [i for i in range(n_queries_val) if folds[i] == fold]

        torch.manual_seed(2027 + fold)
        net = MetaListNetLinear(in_meta_dim)
        opt = torch.optim.AdamW(net.parameters(), lr=0.04, weight_decay=2e-2)
        sched_meta = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35, eta_min=1e-4)
        for ep in range(35):
            net.train()
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), 128):
                batch = [val_q_list[i] for i in perm[s : s + 128]]
                X_b, mask_b, y_b = _collate_2d(batch)
                opt.zero_grad(set_to_none=True)
                logits = net(X_b)
                loss = listnet_bce_loss(logits, y_b, mask_b, bce_weight=0.1)
                loss.backward()
                opt.step()
            sched_meta.step()

        net.eval()
        with torch.no_grad():
            for i in va_idx:
                s, ln = int(val_starts[i]), int(val_lens[i])
                oof_meta_scores[s : s + ln] = net(torch.from_numpy(val_meta_X[s : s + ln])).numpy()
            # Predict dev1 & dev2 incrementally
            d1_fold = np.empty_like(dev1_meta_scores)
            cur = 0
            for s in range(0, len(d1_q_list), 512):
                batch = d1_q_list[s : s + 512]
                X_b, _, _ = _collate_2d(batch)
                out = net(X_b).numpy()
                for bi, (x_i, _) in enumerate(batch):
                    ln = x_i.shape[0]
                    d1_fold[cur : cur + ln] = out[bi, :ln]
                    cur += ln
            dev1_meta_scores += d1_fold / 5.0

            d2_fold = np.empty_like(dev2_meta_scores)
            cur = 0
            for s in range(0, len(d2_q_list), 512):
                batch = d2_q_list[s : s + 512]
                X_b, _, _ = _collate_2d(batch)
                out = net(X_b).numpy()
                for bi, (x_i, _) in enumerate(batch):
                    ln = x_i.shape[0]
                    d2_fold[cur : cur + ln] = out[bi, :ln]
                    cur += ln
            dev2_meta_scores += d2_fold / 5.0

    oof_meta_ndcg = _eval_ndcg10_df(val_keys.select("request_id", "item_id", "label"), oof_meta_scores, val_split_dir)
    print(f"[{name_meta}] 5-fold OOF val_m9 pos NDCG@10 = {oof_meta_ndcg:.6f}", flush=True)

    _save_cand_preds(name_meta, VAL_SLICE, val_keys, oof_meta_scores)
    _save_cand_preds(name_meta, "dev1", dev1_data["keys"], dev1_meta_scores)  # type: ignore
    _save_cand_preds(name_meta, "dev2", dev2_data["keys"], dev2_meta_scores)  # type: ignore

    # 2) Stage-2B Top-40 Focused SetRank Residual Reranker (5-fold user-grouped CV on val_m9)
    top_k_focus = 40

    def _build_top40_records(data_dict: dict, meta_scores: np.ndarray, has_y: bool) -> list[dict]:
        starts_d = data_dict["starts"]
        lens_d = data_dict["lens"]
        z_mat_d = data_dict["z_mat"]
        behav_d = data_dict["behav_X"]
        y_d = data_dict["y"]

        recs = []
        for q_i, (s, ln) in enumerate(zip(starts_d, lens_d)):
            e = s + ln
            m_sc = meta_scores[s:e]
            order_q = np.argsort(-m_sc, kind="mergesort")
            k = min(top_k_focus, ln)
            top_local = order_q[:k]
            top_global = s + top_local

            # Re-normalize meta_scores AND all 13 L1 z_mat strictly within Top-40!
            m_top = m_sc[top_local]
            m_top_z = ((m_top - m_top.mean()) / (m_top.std() + 1e-6)).astype(np.float32)
            m_top_ir = (1.0 / (np.arange(k, dtype=np.float32) + 5.0))[:, None]

            zm_top = z_mat_d[top_global]
            zm_re = (zm_top - zm_top.mean(axis=0, keepdims=True)) / (zm_top.std(axis=0, keepdims=True) + 1e-5)
            disagree_std = zm_re.std(axis=1, keepdims=True)
            disagree_rng = (zm_re.max(axis=1, keepdims=True) - zm_re.min(axis=1, keepdims=True))

            b_top = behav_d[top_global]
            feat_mat = np.hstack([m_top_z[:, None], m_top_ir, zm_re, disagree_std, disagree_rng, b_top]).astype(np.float32)
            recs.append({
                "global_idx": top_global,
                "feat": feat_mat,
                "base_z": m_top_z,
                "y": y_d[top_global] if has_y and y_d is not None else None,
                "s": int(s),
                "e": int(e),
            })
        return recs

    val_top40 = _build_top40_records(val_data, oof_meta_scores, True)
    d1_top40 = _build_top40_records(dev1_data, dev1_meta_scores, False)
    d2_top40 = _build_top40_records(dev2_data, dev2_meta_scores, False)

    # Fit feature scaler on val_top40 behavioral+model columns (only behavioral cols need signed_log1p scaling, scale all cleanly)
    n_top40_dim = val_top40[0]["feat"].shape[1]

    def _collate_top40(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz = len(batch)
        max_k = max(r["feat"].shape[0] for r in batch)
        X_p = np.zeros((bsz, max_k, n_top40_dim), dtype=np.float32)
        bz_p = np.zeros((bsz, max_k), dtype=np.float32)
        mask = np.zeros((bsz, max_k), dtype=bool)
        has_y = batch[0]["y"] is not None
        y_p = np.zeros((bsz, max_k), dtype=np.float32) if has_y else None
        for i, r in enumerate(batch):
            k = r["feat"].shape[0]
            X_p[i, :k] = r["feat"]
            bz_p[i, :k] = r["base_z"]
            mask[i, :k] = True
            if has_y and r["y"] is not None and y_p is not None:
                y_p[i, :k] = r["y"]
        return (
            torch.from_numpy(X_p),
            torch.from_numpy(bz_p),
            torch.from_numpy(mask),
            torch.from_numpy(y_p) if y_p is not None else None,
        )

    oof_top40_scores = oof_meta_scores.copy()
    d1_top40_delta = np.zeros(dev1_meta_scores.shape, dtype=np.float32)
    d2_top40_delta = np.zeros(dev2_meta_scores.shape, dtype=np.float32)

    # Global scaler per fold for leakage-free Top-40 training
    for fold in range(5):
        tr_idx = [i for i in range(n_queries_val) if folds[i] != fold and val_top40[i]["y"].sum() > 0]
        va_idx = [i for i in range(n_queries_val) if folds[i] == fold]

        X_tr_all = np.vstack([val_top40[i]["feat"] for i in tr_idx])
        mean_f, std_f = fit_scaler(X_tr_all)
        del X_tr_all

        def _scale_recs(recs: list[dict], indices: list[int] | None = None) -> list[dict]:
            out_r = []
            it_list = recs if indices is None else [recs[i] for i in indices]
            for r in it_list:
                out_r.append({**r, "feat": transform_features(r["feat"], mean_f, std_f)})
            return out_r

        tr_recs = _scale_recs(val_top40, tr_idx)
        va_recs = _scale_recs(val_top40, va_idx)
        d1_recs = _scale_recs(d1_top40)
        d2_recs = _scale_recs(d2_top40)

        net = Top40ResidualSetRank(n_top40_dim, d_model=96, nhead=4, dropout=0.25)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5)

        best_fold_loss = 1e9
        best_state = None
        for ep in range(10):
            net.train()
            perm = rng.permutation(len(tr_recs))
            for s in range(0, len(perm), 64):
                batch = [tr_recs[i] for i in perm[s : s + 64]]
                X_b, bz_b, mask_b, y_b = _collate_top40(batch)
                opt.zero_grad(set_to_none=True)
                logits = net(X_b, bz_b, mask_b)
                loss = listnet_bce_loss(logits, y_b, mask_b, bce_weight=0.2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            net.eval()
            va_loss = 0.0
            va_nb = 0
            with torch.no_grad():
                for s in range(0, len(va_recs), 128):
                    batch = va_recs[s : s + 128]
                    X_b, bz_b, mask_b, y_b = _collate_top40(batch)
                    logits = net(X_b, bz_b, mask_b)
                    va_loss += float(listnet_bce_loss(logits, y_b, mask_b, bce_weight=0.2).item())
                    va_nb += 1
            va_loss /= max(1, va_nb)
            if va_loss < best_fold_loss:
                best_fold_loss = va_loss
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        assert best_state is not None
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            # OOF val_m9 predictions (keep tail 41..320 strictly below Top-40 min)
            for s in range(0, len(va_recs), 128):
                batch = va_recs[s : s + 128]
                X_b, bz_b, mask_b, _ = _collate_top40(batch)
                out = net(X_b, bz_b, mask_b).numpy()
                for bi, r in enumerate(batch):
                    k = len(r["global_idx"])
                    sc_top = out[bi, :k]
                    oof_top40_scores[r["global_idx"]] = sc_top + 100.0  # ensure Top-40 stays above tail 41..320

            for recs_d, acc_arr in ((d1_recs, d1_top40_delta), (d2_recs, d2_top40_delta)):
                for s in range(0, len(recs_d), 256):
                    batch = recs_d[s : s + 256]
                    X_b, bz_b, mask_b, _ = _collate_top40(batch)
                    out = net(X_b, bz_b, mask_b).numpy()
                    for bi, r in enumerate(batch):
                        k = len(r["global_idx"])
                        acc_arr[r["global_idx"]] += (out[bi, :k] + 100.0) / 5.0

    # For dev1 & dev2 tail items (ranks 41..320), preserve meta_scores order strictly below +100 offset
    def _merge_top40_with_tail(meta_scores: np.ndarray, top40_arr: np.ndarray, starts_d: np.ndarray, lens_d: np.ndarray) -> np.ndarray:
        merged = meta_scores.copy()
        for s, ln in zip(starts_d, lens_d):
            e = s + ln
            # Normalize tail to [-10, 0] and overwrite Top-40 with top40_arr (which is ~[95, 105])
            sub_m = merged[s:e]
            sub_m = (sub_m - sub_m.max()) - 1.0
            merged[s:e] = sub_m
            mask_top = top40_arr[s:e] > 50.0
            merged[s:e][mask_top] = top40_arr[s:e][mask_top]
        return merged

    d1_top40_final = _merge_top40_with_tail(dev1_meta_scores, d1_top40_delta, dev1_data["starts"], dev1_data["lens"])  # type: ignore
    d2_top40_final = _merge_top40_with_tail(dev2_meta_scores, d2_top40_delta, dev2_data["starts"], dev2_data["lens"])  # type: ignore

    oof_top40_ndcg = _eval_ndcg10_df(val_keys.select("request_id", "item_id", "label"), oof_top40_scores, val_split_dir)
    print(f"[{name_top40}] 5-fold OOF val_m9 pos NDCG@10 = {oof_top40_ndcg:.6f}", flush=True)

    _save_cand_preds(name_top40, VAL_SLICE, val_keys, oof_top40_scores)
    _save_cand_preds(name_top40, "dev1", dev1_data["keys"], d1_top40_final)  # type: ignore
    _save_cand_preds(name_top40, "dev2", dev2_data["keys"], d2_top40_final)  # type: ignore

    # 3) Smooth blend strictly tuned on 5-fold OOF val_m9 (normalized within Top-40 so tail items stay < 0)
    def _blend_final(
        meta_sc: np.ndarray,
        top40_sc: np.ndarray,
        is_seen_arr: np.ndarray,
        starts_d: np.ndarray,
        lens_d: np.ndarray,
        w: float,
        beta_seen: float = 0.0,
    ) -> np.ndarray:
        out = np.empty_like(meta_sc)
        for s, ln in zip(starts_d, lens_d):
            e = s + ln
            m_sub = meta_sc[s:e]
            t_sub = top40_sc[s:e]
            mask_top = t_sub > 50.0
            # Keep tail strictly < 0 ordered by meta_sc
            tail = (m_sub - float(m_sub.max())) - 1.0
            out[s:e] = tail
            if mask_top.any():
                mt = m_sub[mask_top]
                tt = t_sub[mask_top] - 100.0
                zm = (mt - float(mt.mean())) / (float(mt.std()) + 1e-6)
                zt = (tt - float(tt.mean())) / (float(tt.std()) + 1e-6)
                out[s:e][mask_top] = 100.0 + w * zm + (1.0 - w) * zt + beta_seen * is_seen_arr[s:e][mask_top]
        return out

    best_w = 0.5
    best_beta = 0.0
    best_oof = -1.0
    val_seen = val_data["is_seen"]  # type: ignore
    for w in np.linspace(0.0, 1.0, 21):
        for beta in (-0.25, -0.1, 0.0, 0.1, 0.25):
            sc_blend = _blend_final(oof_meta_scores, oof_top40_scores, val_seen, val_starts, val_lens, float(w), float(beta))
            nd = _eval_ndcg10_df(val_keys.select("request_id", "item_id", "label"), sc_blend, val_split_dir)
            if nd > best_oof:
                best_oof = nd
                best_w = float(w)
                best_beta = float(beta)
    print(
        f"[{name_final}] tuned w_meta={best_w:.2f}, beta_seen={best_beta:.2f} | "
        f"5-fold OOF val_m9 pos NDCG@10 = {best_oof:.6f}",
        flush=True,
    )

    oof_final = _blend_final(oof_meta_scores, oof_top40_scores, val_seen, val_starts, val_lens, best_w, best_beta)
    d1_final = _blend_final(dev1_meta_scores, d1_top40_final, dev1_data["is_seen"], dev1_data["starts"], dev1_data["lens"], best_w, best_beta)  # type: ignore
    d2_final = _blend_final(dev2_meta_scores, d2_top40_final, dev2_data["is_seen"], dev2_data["starts"], dev2_data["lens"], best_w, best_beta)  # type: ignore

    _save_cand_preds(name_final, VAL_SLICE, val_keys, oof_final)
    _save_cand_preds(name_final, "dev1", dev1_data["keys"], d1_final)  # type: ignore
    _save_cand_preds(name_final, "dev2", dev2_data["keys"], d2_final)  # type: ignore

    meta_out = {
        "oof_meta_listnet_ndcg10": oof_meta_ndcg,
        "oof_stage2b_top40_ndcg10": oof_top40_ndcg,
        "oof_final_grand_ensemble_ndcg10": best_oof,
        "w_meta": best_w,
        "beta_seen": best_beta,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (MODELS_DIR / name_final).mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / name_final / "meta.json").write_text(json.dumps(meta_out, indent=2))
    return meta_out


def run_top40_convex_blend(model_name: str = "final_pareto_blend") -> dict[str, object]:
    """Tune a regularized simplex blend inside Top-40 strictly on val_m9 across 4 diverse top models."""
    t0 = time.perf_counter()
    blend_models = [
        "stage2b_top40_setrank_v2",
        "setrank_v2",
        "lgbm_binary_v2",
        "hybrid_gbdt_neural_pool320",
    ]
    n_m = len(blend_models)

    def _prepare_split(split_name: str, include_label: bool) -> dict[str, object]:
        cols = ["request_id", "item_id"] + (["label"] if include_label else [])
        base = pl.read_parquet(CACHE_320 / f"{split_name}.parquet", columns=cols).sort(
            "request_id", maintain_order=True
        )
        keys = base.select("request_id", "item_id")
        raw_cols: list[np.ndarray] = []
        for m_name in blend_models:
            pm = pl.read_parquet(PREDS_DIR / m_name / f"{split_name}.parquet").select(
                "request_id", "item_id", pl.col("score").cast(pl.Float64)
            )
            joined = keys.join(pm, on=["request_id", "item_id"], how="left")
            if joined.height != base.height:
                raise ValueError(f"Row mismatch joining {m_name} on {split_name}: {joined.height} != {base.height}")
            raw_cols.append(joined["score"].to_numpy())
        mat = np.column_stack(raw_cols)  # (N, 4)

        req_arr = base["request_id"].to_numpy()
        _, first_idx, counts = np.unique(req_arr, return_index=True, return_counts=True)
        order = np.argsort(first_idx)
        starts = first_idx[order]
        lens = counts[order]

        z_top = np.zeros_like(mat, dtype=np.float32)
        tail_scores = np.zeros(base.height, dtype=np.float32)
        mask_top_all = np.zeros(base.height, dtype=bool)

        for s, ln in zip(starts, lens):
            e = s + ln
            m0 = mat[s:e, 0]
            mask_top = m0 > 50.0
            mask_top_all[s:e] = mask_top
            if (~mask_top).any():
                m0_tail = m0[~mask_top]
                tail_scores[s:e][~mask_top] = (m0_tail - float(np.nanmax(m0_tail))) - 1.0
            if mask_top.any():
                sub = mat[s:e][mask_top].copy()
                sub[:, 0] = sub[:, 0] - 100.0
                for j in range(1, n_m):
                    col = sub[:, j]
                    nan_m = np.isnan(col)
                    if nan_m.all():
                        sub[:, j] = 0.0
                    elif nan_m.any():
                        sub[nan_m, j] = float(np.nanmin(col)) - 0.5
                mu = sub.mean(axis=0, keepdims=True)
                sd = sub.std(axis=0, keepdims=True) + 1e-6
                z_top[s:e][mask_top] = ((sub - mu) / sd).astype(np.float32)

        return {
            "keys": base,
            "starts": starts,
            "lens": lens,
            "z_top": z_top,
            "tail_scores": tail_scores,
            "mask_top": mask_top_all,
        }

    val_d = _prepare_split(VAL_SLICE, include_label=True)
    val_split_dir = ROOT / "artifacts/train_splits" / VAL_SLICE
    val_keys: pl.DataFrame = val_d["keys"]  # type: ignore

    # Build dense Top-40 tensors for fast exact simplex grid evaluation on val_m9
    targets_df = pl.read_parquet(val_split_dir / "targets.parquet")
    tgt_counts = targets_df.group_by("request_id").len()
    tgt_count_map = dict(tgt_counts.iter_rows())
    gains = np.array([1.0 / math.log2(i + 2) for i in range(10)], dtype=np.float64)

    val_starts: np.ndarray = val_d["starts"]  # type: ignore
    val_lens: np.ndarray = val_d["lens"]  # type: ignore
    val_z_top: np.ndarray = val_d["z_top"]  # type: ignore
    val_mask_top: np.ndarray = val_d["mask_top"]  # type: ignore
    val_y = val_keys["label"].to_numpy().astype(np.float64)
    val_reqs = val_keys["request_id"].to_numpy()

    n_q = len(val_starts)
    max_k = 40
    Q_z = np.full((n_q, max_k, n_m), -1e9, dtype=np.float64)
    Q_y = np.zeros((n_q, max_k), dtype=np.float64)
    Q_idcg = np.zeros(n_q, dtype=np.float64)
    for qi, (s, ln) in enumerate(zip(val_starts, val_lens)):
        e = s + ln
        mt = val_mask_top[s:e]
        k = int(mt.sum())
        if k > 0:
            k_use = min(k, max_k)
            Q_z[qi, :k_use] = val_z_top[s:e][mt][:k_use]
            Q_y[qi, :k_use] = val_y[s:e][mt][:k_use]
        n_rel = int(tgt_count_map.get(val_reqs[s], 0))
        if n_rel > 0:
            Q_idcg[qi] = gains[: min(10, n_rel)].sum()

    pos_q_mask = Q_idcg > 0
    Q_z_pos = Q_z[pos_q_mask]
    Q_y_pos = Q_y[pos_q_mask]
    Q_idcg_pos = Q_idcg[pos_q_mask]
    n_pos_q = int(pos_q_mask.sum())

    # Simplex grid with step=0.05 (20 units), w0 >= 0.25 (5 units)
    best_obj = -1e9
    best_ndcg_fast = -1.0
    best_w = (1.0, 0.0, 0.0, 0.0)
    grid_count = 0
    for i0 in range(5, 21):
        rem0 = 20 - i0
        for i1 in range(rem0 + 1):
            rem1 = rem0 - i1
            for i2 in range(rem1 + 1):
                i3 = rem1 - i2
                w = (i0 / 20.0, i1 / 20.0, i2 / 20.0, i3 / 20.0)
                grid_count += 1
                w_arr = np.array(w, dtype=np.float64)
                sc = Q_z_pos @ w_arr  # (n_pos_q, 40)
                top10_idx = np.argpartition(-sc, kth=9, axis=1)[:, :10]
                top10_sc = np.take_along_axis(sc, top10_idx, axis=1)
                order10 = np.argsort(-top10_sc, axis=1, kind="mergesort")
                ranked_idx = np.take_along_axis(top10_idx, order10, axis=1)
                rel10 = np.take_along_axis(Q_y_pos, ranked_idx, axis=1)
                ndcg_fast = float(((rel10 @ gains) / Q_idcg_pos).sum() / n_pos_q)
                reg = 1e-4 * sum((wi - 0.25) ** 2 for wi in w)
                obj = ndcg_fast - reg
                if obj > best_obj:
                    best_obj = obj
                    best_ndcg_fast = ndcg_fast
                    best_w = w

    def _apply_blend(d: dict[str, object], w: tuple[float, ...]) -> np.ndarray:
        z_top_d: np.ndarray = d["z_top"]  # type: ignore
        tail_d: np.ndarray = d["tail_scores"]  # type: ignore
        mask_d: np.ndarray = d["mask_top"]  # type: ignore
        out = tail_d.copy()
        w_arr = np.array(w, dtype=np.float32)
        out[mask_d] = 100.0 + (z_top_d[mask_d] @ w_arr)
        return out

    val_scores = _apply_blend(val_d, best_w)
    val_ndcg_exact = _eval_ndcg10_df(val_keys.select("request_id", "item_id", "label"), val_scores, val_split_dir)
    _save_cand_preds(model_name, VAL_SLICE, val_keys, val_scores)

    for sname in ("dev1", "dev2"):
        sd = _prepare_split(sname, include_label=False)
        sc = _apply_blend(sd, best_w)
        _save_cand_preds(model_name, sname, sd["keys"], sc)  # type: ignore

    meta_out = {
        "model_name": model_name,
        "blend_models": blend_models,
        "weights": list(best_w),
        "grid_points": grid_count,
        "val_m9_ndcg10_fast": best_ndcg_fast,
        "val_m9_ndcg10_pos": val_ndcg_exact,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (MODELS_DIR / model_name).mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / model_name / "meta.json").write_text(json.dumps(meta_out, indent=2))
    print(
        f"[{model_name}] weights={best_w} | val_m9 pos NDCG@10 = {val_ndcg_exact:.6f} "
        f"(fast={best_ndcg_fast:.6f}, grid={grid_count}) in {meta_out['elapsed_seconds']:.2f}s",
        flush=True,
    )
    return meta_out


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["stacking", "pareto_blend"], default="pareto_blend")
    p.add_argument("--suffix", default="")
    p.add_argument("--model-name", default="final_pareto_blend")
    args = p.parse_args()
    if args.mode == "stacking":
        res = run_stacking_pipeline(suffix=args.suffix)
    else:
        res = run_top40_convex_blend(model_name=args.model_name)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
