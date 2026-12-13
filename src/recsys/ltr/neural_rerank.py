"""PyTorch Listwise Neural Rerankers: SetRank Cross-Candidate Transformer & DCNv2-ListNet."""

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

from ..data import ROOT
from .train_gbdt import (
    LTR_CACHE,
    MODELS_DIR,
    PREDS_DIR,
    TRAIN_SLICES,
    VAL_SLICE,
    _clip_age_features,
    _eval_ndcg10_df,
    _save_cand_preds,
)

torch.set_num_threads(4)


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xt = signed_log1p(X)
    mean = Xt.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(Xt.std(axis=0, dtype=np.float64), 1e-4).astype(np.float32)
    return mean, std


def transform_features(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Xt = signed_log1p(X)
    Xt = (Xt - mean[None, :]) / std[None, :]
    return np.clip(Xt, -8.0, 8.0).astype(np.float32)


def _pack_queries(
    req_ids: np.ndarray,
    X_scaled: np.ndarray,
    y: np.ndarray | None,
    *,
    positive_queries_only: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray | None]], np.ndarray]:
    """Group contiguous sorted rows into per-query slices (start, end) or arrays."""
    _, first_idx, counts = np.unique(req_ids, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    starts = first_idx[order]
    lens = counts[order]

    queries: list[tuple[np.ndarray, np.ndarray | None]] = []
    kept_indices: list[tuple[int, int]] = []
    for s, ln in zip(starts, lens):
        e = s + ln
        if positive_queries_only and y is not None:
            if y[s:e].sum() == 0:
                continue
        queries.append((X_scaled[s:e], y[s:e] if y is not None else None))
        kept_indices.append((int(s), int(e)))
    return queries, np.asarray(kept_indices, dtype=np.int64)


def _collate_batch(
    batch: list[tuple[np.ndarray, np.ndarray | None]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    bsz = len(batch)
    max_len = max(x.shape[0] for x, _ in batch)
    dim = batch[0][0].shape[1]

    X_pad = np.zeros((bsz, max_len, dim), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=bool)
    has_y = batch[0][1] is not None
    y_pad = np.zeros((bsz, max_len), dtype=np.float32) if has_y else None

    for i, (x, y) in enumerate(batch):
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


class SetRankTransformer(nn.Module):
    """Cross-candidate self-attention Transformer reranker."""

    def __init__(self, in_dim: int, d_model: int = 128, nhead: int = 4, dropout: float = 0.15):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h0 = self.input_proj(x)
        h = self.encoder(h0, src_key_padding_mask=~valid_mask)
        out = self.head(h + h0).squeeze(-1)
        return out


class DCNv2CrossLayer(nn.Module):
    """Low-rank Deep & Cross Network v2 layer."""

    def __init__(self, dim: int, rank: int = 32):
        super().__init__()
        self.v = nn.Linear(dim, rank, bias=False)
        self.u = nn.Linear(rank, dim, bias=True)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.u(self.v(xl)) + xl


class DCNv2ListNet(nn.Module):
    """DCNv2 cross network + residual MLP with listwise ListNet training."""

    def __init__(self, in_dim: int, d_model: int = 128, rank: int = 32, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.cross_layers = nn.ModuleList([DCNv2CrossLayer(d_model, rank) for _ in range(3)])
        self.cross_norm = nn.LayerNorm(d_model)

        self.deep1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.deep2 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.deep_norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x0 = self.in_proj(x)
        xc = x0
        for cl in self.cross_layers:
            xc = cl(x0, xc)
        xc = self.cross_norm(xc)

        xd = x0
        xd = xd + self.deep1(xd)
        xd = xd + self.deep2(xd)
        xd = self.deep_norm(xd)

        return self.head(torch.cat([xc, xd], dim=-1)).squeeze(-1)


def listnet_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    bce_weight: float = 0.3,
) -> torch.Tensor:
    """ListNet softmax cross-entropy over valid candidates + auxiliary BCE calibration."""
    masked_logits = logits.masked_fill(~valid_mask, -1e4)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    pos_sum = labels.sum(dim=-1, keepdim=True)
    target_dist = labels / torch.clamp(pos_sum, min=1.0)
    has_pos = (pos_sum.squeeze(-1) > 0).float()
    list_loss = -(target_dist * log_probs).sum(dim=-1)
    list_loss = (list_loss * has_pos).sum() / torch.clamp(has_pos.sum(), min=1.0)

    bce = F.binary_cross_entropy_with_logits(
        logits[valid_mask], labels[valid_mask]
    )
    return list_loss + bce_weight * bce


@torch.no_grad()
def predict_queries(
    model: nn.Module,
    queries: list[tuple[np.ndarray, np.ndarray | None]],
    total_rows: int,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    preds = np.empty(total_rows, dtype=np.float32)
    cursor = 0
    for s in range(0, len(queries), batch_size):
        batch = queries[s : s + batch_size]
        X_b, mask_b, _ = _collate_batch(batch)
        logits = model(X_b, mask_b).numpy()
        for i, (x, _) in enumerate(batch):
            ln = x.shape[0]
            preds[cursor : cursor + ln] = logits[i, :ln]
            cursor += ln
    assert cursor == total_rows
    return preds


def train_and_predict_neural(model_name: str, config: dict) -> None:
    t0 = time.perf_counter()
    torch.manual_seed(int(config.get("seed", 2027)))
    rng = np.random.default_rng(int(config.get("seed", 2027)))

    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    arch = config["arch"]  # "setrank" or "dcnv2"
    epochs = int(config.get("epochs", 14))
    batch_size = int(config.get("batch_size", 64))
    lr = float(config.get("lr", 1.5e-3))
    weight_decay = float(config.get("weight_decay", 1e-3))
    top3_swa = bool(config.get("top3_swa", False))
    clip_age_14d = bool(config.get("clip_age_14d", False))

    cache_dir = Path(config["ltr_cache_dir"]) if config.get("ltr_cache_dir") else LTR_CACHE
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    train_slices = list(config.get("train_slices", TRAIN_SLICES))
    val_slice = config.get("val_slice", VAL_SLICE)

    val_df = pl.read_parquet(cache_dir / f"{val_slice}.parquet").sort("request_id", maintain_order=True)
    if clip_age_14d:
        val_df = _clip_age_features(val_df)
    feature_cols = [c for c in val_df.columns if c not in ("request_id", "item_id", "label")]

    train_dfs = []
    for sname in train_slices:
        sdf = (
            pl.read_parquet(cache_dir / f"{sname}.parquet")
            .sort("request_id", maintain_order=True)
            .with_columns((pl.lit(f"{sname}:") + pl.col("request_id")).alias("request_id"))
        )
        if clip_age_14d:
            sdf = _clip_age_features(sdf)
        train_dfs.append(sdf)
    train_df = pl.concat(train_dfs).sort("request_id", maintain_order=True)
    del train_dfs
    gc.collect()

    X_tr_raw = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr = train_df["label"].to_numpy().astype(np.float32)
    req_tr = train_df["request_id"].to_numpy()
    del train_df
    gc.collect()

    mean, std = fit_scaler(X_tr_raw)
    np.savez(model_dir / "scaler.npz", mean=mean, std=std, feature_cols=np.asarray(feature_cols))

    X_tr_s = transform_features(X_tr_raw, mean, std)
    del X_tr_raw
    gc.collect()

    train_queries, _ = _pack_queries(req_tr, X_tr_s, y_tr, positive_queries_only=True)
    del X_tr_s, y_tr, req_tr
    gc.collect()

    X_val_raw = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val_s = transform_features(X_val_raw, mean, std)
    y_val = val_df["label"].to_numpy().astype(np.float32)
    req_val = val_df["request_id"].to_numpy()
    del X_val_raw
    gc.collect()

    val_queries, _ = _pack_queries(req_val, X_val_s, None, positive_queries_only=False)
    del X_val_s, req_val
    gc.collect()

    in_dim = len(feature_cols)
    if arch == "setrank":
        model: nn.Module = SetRankTransformer(
            in_dim,
            d_model=int(config.get("d_model", 128)),
            nhead=int(config.get("nhead", 4)),
            dropout=float(config.get("dropout", 0.15)),
        )
    elif arch == "dcnv2":
        model = DCNv2ListNet(
            in_dim,
            d_model=int(config.get("d_model", 128)),
            rank=int(config.get("rank", 32)),
            dropout=float(config.get("dropout", 0.15)),
        )
    else:
        raise ValueError(f"Unknown neural arch: {arch}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    val_keys = val_df.select("request_id", "item_id", "label")
    val_split_dir = ROOT / "artifacts/train_splits" / val_slice
    best_ndcg = -1.0
    best_state = None
    best_val_preds = None
    top_checkpoints: list[tuple[float, dict[str, torch.Tensor]]] = []

    print(
        f"[{model_name}] arch={arch} train_pos_queries={len(train_queries)} "
        f"val_queries={len(val_queries)} dim={in_dim} top3_swa={top3_swa}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_queries))
        tot_loss = 0.0
        n_batches = 0
        t_ep = time.perf_counter()
        for s in range(0, len(order), batch_size):
            b_idx = order[s : s + batch_size]
            batch = [train_queries[i] for i in b_idx]
            X_b, mask_b, y_b = _collate_batch(batch)
            opt.zero_grad(set_to_none=True)
            logits = model(X_b, mask_b)
            loss = listnet_bce_loss(logits, y_b, mask_b, bce_weight=float(config.get("bce_weight", 0.3)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1
        sched.step()

        val_preds = predict_queries(model, val_queries, val_df.height)
        val_ndcg = _eval_ndcg10_df(val_keys, val_preds, val_split_dir)
        state_copy = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        top_checkpoints.append((val_ndcg, state_copy))
        top_checkpoints.sort(key=lambda x: -x[0])
        top_checkpoints = top_checkpoints[:3]

        marker = ""
        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            best_state = state_copy
            best_val_preds = val_preds
            marker = " *BEST*"
        print(
            f"  ep {ep:02d}/{epochs} | loss={tot_loss/max(1,n_batches):.4f} | "
            f"val_m9 pos NDCG@10={val_ndcg:.6f}{marker} ({time.perf_counter() - t_ep:.1f}s)",
            flush=True,
        )

    assert best_state is not None and best_val_preds is not None
    if top3_swa and len(top_checkpoints) >= 2:
        avg_state = {}
        for k in top_checkpoints[0][1]:
            avg_state[k] = sum(st[k] for _, st in top_checkpoints) / float(len(top_checkpoints))
        model.load_state_dict(avg_state)
        swa_val_preds = predict_queries(model, val_queries, val_df.height)
        swa_ndcg = _eval_ndcg10_df(val_keys, swa_val_preds, val_split_dir)
        print(f"  [{model_name}] SWA top-{len(top_checkpoints)} val_m9 NDCG@10 = {swa_ndcg:.6f} (vs single {best_ndcg:.6f})", flush=True)
        if swa_ndcg >= best_ndcg:
            best_state = avg_state
            best_val_preds = swa_val_preds
            best_ndcg = swa_ndcg

    model.load_state_dict(best_state)
    torch.save(best_state, model_dir / "model.pt")
    _save_cand_preds(model_name, val_slice, val_df, best_val_preds)
    del train_queries, val_queries, val_df, val_keys
    gc.collect()

    # Predict dev1 & dev2
    for sname in ("dev1", "dev2"):
        sdf = pl.read_parquet(cache_dir / f"{sname}.parquet").sort("request_id", maintain_order=True)
        if clip_age_14d:
            sdf = _clip_age_features(sdf)
        X_s_raw = sdf.select(feature_cols).to_numpy().astype(np.float32)
        X_s = transform_features(X_s_raw, mean, std)
        req_s = sdf["request_id"].to_numpy()
        del X_s_raw
        gc.collect()
        s_queries, _ = _pack_queries(req_s, X_s, None, positive_queries_only=False)
        del X_s, req_s
        gc.collect()
        preds_s = predict_queries(model, s_queries, sdf.height)
        _save_cand_preds(model_name, sname, sdf, preds_s)
        del sdf, s_queries, preds_s
        gc.collect()

    (model_dir / "meta.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "arch": arch,
                "val_m9_ndcg10_pos": best_ndcg,
                "elapsed_seconds": time.perf_counter() - t0,
            },
            indent=2,
        )
    )
    print(f"[{model_name}] finished best val_m9 NDCG@10={best_ndcg:.6f} in {time.perf_counter() - t0:.1f}s", flush=True)
