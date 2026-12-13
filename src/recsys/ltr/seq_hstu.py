"""Neural Sequential Intent Model (HSTU-lite Gated Causal Self-Attention + Candidate Target-Attention)."""

from __future__ import annotations

import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import CACHE, GROUP, HOUR, MESSAGE, ROOT, TIME
from ..retrieval import build_or_load_global_embeddings, build_or_load_item_stats
from .neural_rerank import listnet_bce_loss
from .train_gbdt import (
    LTR_CACHE,
    MODELS_DIR,
    TRAIN_SLICES,
    VAL_SLICE,
    _eval_ndcg10_df,
    _save_cand_preds,
)

torch.set_num_threads(4)

SEQ_CACHE = ROOT / "artifacts/seq_cache"


class HSTUBlock(nn.Module):
    """HSTU-style gated pointwise-attention block with causal masking."""

    def __init__(self, d_model: int = 96, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.uvqk = nn.Linear(d_model, d_model * 4)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), valid_mask: (B, L)
        B, L, D = x.shape
        h = self.norm1(x)
        uvqk = F.silu(self.uvqk(h))
        u, v, q, k = uvqk.chunk(4, dim=-1)

        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        u = u.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        # Causal + key padding mask
        causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=x.device))
        attn_mask = causal.unsqueeze(0).unsqueeze(0) & valid_mask.unsqueeze(1).unsqueeze(2)
        attn = F.silu(scores) * attn_mask.float()
        denom = torch.clamp(valid_mask.sum(dim=-1, keepdim=True).float(), min=1.0).unsqueeze(1).unsqueeze(2)
        attn = attn / denom
        attn = self.drop(attn)

        agg = u * torch.matmul(attn, v)
        agg = agg.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.out_proj(agg))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class HSTUBSTModel(nn.Module):
    """HSTU causal sequence encoder + multi-head candidate target-attention scorer."""

    def __init__(self, emb_dim: int = 48, seq_stat_dim: int = 8, cand_extra_dim: int = 6, d_model: int = 96):
        super().__init__()
        self.seq_cont_proj = nn.Sequential(
            nn.Linear(emb_dim + seq_stat_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.ev_emb = nn.Embedding(4, d_model)
        self.dt_emb = nn.Embedding(16, d_model)
        self.same_grp_emb = nn.Embedding(2, d_model)
        self.same_loc_emb = nn.Embedding(2, d_model)
        self.after_anc_emb = nn.Embedding(2, d_model)
        self.is_anc_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Embedding(32, d_model)
        self.seq_in_norm = nn.LayerNorm(d_model)

        self.hstu_layers = nn.ModuleList([HSTUBlock(d_model, n_heads=4, dropout=0.15) for _ in range(2)])
        self.seq_out_norm = nn.LayerNorm(d_model)

        self.cand_proj = nn.Sequential(
            nn.Linear(emb_dim + seq_stat_dim + cand_extra_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.target_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.scorer = nn.Sequential(
            nn.Linear(d_model * 4 + 1, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        seq_cont: torch.Tensor,      # (B, L, 56)
        seq_cats: torch.Tensor,      # (B, L, 6): ev, dt_b, same_grp, same_loc, after_anc, is_anc
        seq_mask: torch.Tensor,      # (B, L) bool
        cand_feat: torch.Tensor,     # (B, C, 62)
        cand_mask: torch.Tensor,     # (B, C) bool
    ) -> torch.Tensor:
        B, L, _ = seq_cont.shape
        pos_ids = torch.arange(L, device=seq_cont.device).unsqueeze(0).expand(B, L)
        h = (
            self.seq_cont_proj(seq_cont)
            + self.ev_emb(seq_cats[:, :, 0])
            + self.dt_emb(seq_cats[:, :, 1])
            + self.same_grp_emb(seq_cats[:, :, 2])
            + self.same_loc_emb(seq_cats[:, :, 3])
            + self.after_anc_emb(seq_cats[:, :, 4])
            + self.is_anc_emb(seq_cats[:, :, 5])
            + self.pos_emb(pos_ids)
        )
        h = self.seq_in_norm(h)
        for blk in self.hstu_layers:
            h = blk(h, seq_mask)
        h = self.seq_out_norm(h)

        # Last valid step representation per sequence
        last_idx = torch.clamp(seq_mask.sum(dim=1) - 1, min=0)
        h_last = h[torch.arange(B, device=h.device), last_idx]  # (B, D)

        e_c = self.cand_proj(cand_feat)  # (B, C, D)
        dot_last = (e_c * h_last.unsqueeze(1)).sum(dim=-1, keepdim=True) / (e_c.shape[-1] ** 0.5)

        # Target attention: query=e_c, key/value=h
        key_pad = ~seq_mask
        # Guard against all-False rows (shouldn't happen, fallback to position 0)
        all_pad = key_pad.all(dim=-1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False

        ctx_c, _ = self.target_attn(e_c, h, h, key_padding_mask=key_pad, need_weights=False)
        h_last_exp = h_last.unsqueeze(1).expand_as(e_c)
        joint = torch.cat([e_c, ctx_c, e_c * ctx_c, h_last_exp, dot_last], dim=-1)
        return self.scorer(joint).squeeze(-1)


def _slice_split_dir(slice_name: str) -> Path:
    if slice_name in ("dev1", "dev2", "holdout"):
        return CACHE / slice_name
    return ROOT / "artifacts/train_splits" / slice_name


def _prepare_slice_sequence_data(
    slice_name: str,
    max_seq_len: int = 32,
) -> dict[str, object]:
    """Extract leak-free sequence features and aligned candidate behavioral features for slice_name."""
    t0 = time.perf_counter()
    split_dir = _slice_split_dir(slice_name)
    manifest = json.loads((split_dir / "manifest.json").read_text())
    cutoff = int(manifest["cutoff_us"])

    req = pl.read_parquet(split_dir / "requests.parquet")
    item_stats = build_or_load_item_stats(split_dir)
    item_ids_emb, emb_f16 = build_or_load_global_embeddings(split_dir)
    emb_f32 = emb_f16.astype(np.float32)
    emb_map = {int(it): idx for idx, it in enumerate(item_ids_emb)}

    # 8 normalized item stats lookup
    st_df = item_stats.select(
        "item_id", "microcat_id", "region_id", "location_id",
        np.log1p(pl.col("views_14d").cast(pl.Float32)).alias("s0"),
        np.log1p(pl.col("views_24h").cast(pl.Float32)).alias("s1"),
        np.log1p(pl.col("msgs_14d").cast(pl.Float32)).alias("s2"),
        np.log1p(pl.col("favs_14d").cast(pl.Float32)).alias("s3"),
        np.log1p(pl.col("recency_hours").cast(pl.Float32)).alias("s4"),
        np.log1p(pl.col("age_hours").cast(pl.Float32)).alias("s5"),
        (pl.col("conv_rate").cast(pl.Float32) * 10.0).alias("s6"),
        pl.col("fresh_score").cast(pl.Float32).alias("s7"),
    )
    item_meta: dict[int, tuple[int, int, int, np.ndarray]] = {}
    for it, mc, rg, loc, s0, s1, s2, s3, s4, s5, s6, s7 in st_df.iter_rows():
        item_meta[int(it)] = (
            int(mc), int(rg), int(loc),
            np.asarray([s0, s1, s2, s3, s4, s5, s6, s7], dtype=np.float32),
        )

    uh = (
        pl.read_parquet(split_dir / "user_history.parquet")
        .select("user_id", "item_id", "event_type", TIME)
        .sort(["user_id", TIME], descending=[False, True])
        .group_by("user_id", maintain_order=False)
        .head(max_seq_len)
        .sort(["user_id", TIME], descending=[False, False])
    )
    user_seqs: dict[int, list[tuple[int, str, int]]] = defaultdict(list)
    for u, it, ev, ts in uh.iter_rows():
        user_seqs[int(u)].append((int(it), str(ev), int(ts)))

    # Load LTR candidate table sorted by request_id
    ltr_cols = [
        "request_id", "item_id", "same_location", "is_seen",
        "ui_n_views", "ui_n_favs", "ui_hours_since_last", "in_emb",
    ]
    ltr = pl.read_parquet(LTR_CACHE / f"{slice_name}.parquet")
    has_label = "label" in ltr.columns
    if has_label:
        ltr_cols.append("label")
    ltr = ltr.select(ltr_cols).sort("request_id", maintain_order=True)

    # Map request_id -> metadata
    req_meta = {
        q: (int(u), int(anc), int(anc_t), int(mc), int(rg))
        for q, u, anc, anc_t, mc, rg in req.select(
            "request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", *GROUP
        ).iter_rows()
    }

    req_arr = ltr["request_id"].to_numpy()
    _, first_idx, counts = np.unique(req_arr, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    starts = first_idx[order]
    lens = counts[order]

    c_item_arr = ltr["item_id"].to_numpy()
    c_extra_mat = np.column_stack([
        ltr["same_location"].to_numpy().astype(np.float32),
        ltr["is_seen"].to_numpy().astype(np.float32),
        np.log1p(ltr["ui_n_views"].to_numpy().astype(np.float32)),
        np.log1p(ltr["ui_n_favs"].to_numpy().astype(np.float32)),
        np.log1p(np.minimum(ltr["ui_hours_since_last"].to_numpy().astype(np.float32), 2000.0)),
        ltr["in_emb"].to_numpy().astype(np.float32),
    ]).astype(np.float32)
    y_arr = ltr["label"].to_numpy().astype(np.float32) if has_label else None

    ev_code = {"view": 1, "favorite": 2, MESSAGE: 3}
    zero_emb = np.zeros(48, dtype=np.float32)
    zero_st = np.zeros(8, dtype=np.float32)

    q_records = []
    for s, ln in zip(starts, lens):
        e = s + ln
        q_id = str(req_arr[s])
        u, anc, anc_t, mc, rg = req_meta[q_id]
        anc_meta = item_meta.get(anc)
        anc_loc = anc_meta[2] if anc_meta is not None else -1

        seq = user_seqs.get(u, [])
        if not seq:
            seq = [(anc, "view", anc_t)]
        seq = seq[-max_seq_len:]
        L = len(seq)
        s_cont = np.zeros((L, 56), dtype=np.float32)
        s_cats = np.zeros((L, 6), dtype=np.int64)
        for t_idx, (it, ev, ts) in enumerate(seq):
            e_row = emb_map.get(it)
            if e_row is not None:
                s_cont[t_idx, :48] = emb_f32[e_row]
            meta = item_meta.get(it)
            if meta is not None:
                s_cont[t_idx, 48:] = meta[3]
                sg = 1 if (meta[0] == mc and meta[1] == rg) else 0
                sl = 1 if (anc_loc != -1 and meta[2] == anc_loc) else 0
            else:
                sg, sl = 0, 0
            mins_ago = max(0.0, (cutoff - ts) / (60.0 * 1_000_000.0))
            dt_b = min(15, int(np.log2(1.0 + mins_ago)))
            s_cats[t_idx] = (
                ev_code.get(ev, 1),
                dt_b,
                sg,
                sl,
                1 if ts > anc_t else 0,
                1 if it == anc else 0,
            )

        # Candidate features (C, 62)
        c_its = c_item_arr[s:e]
        C = len(c_its)
        c_feat = np.zeros((C, 62), dtype=np.float32)
        for ci, it in enumerate(c_its):
            it_i = int(it)
            e_row = emb_map.get(it_i)
            if e_row is not None:
                c_feat[ci, :48] = emb_f32[e_row]
            meta = item_meta.get(it_i)
            if meta is not None:
                c_feat[ci, 48:56] = meta[3]
        c_feat[:, 56:] = c_extra_mat[s:e]

        q_y = y_arr[s:e] if y_arr is not None else None
        q_records.append((s_cont, s_cats, c_feat, q_y))

    print(f"[seq_hstu] prepared {slice_name} ({len(q_records)} queries) in {time.perf_counter() - t0:.2f}s", flush=True)
    return {"records": q_records, "ltr_keys": ltr.select("request_id", "item_id", *(["label"] if has_label else []))}


def _collate_seq_batch(
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    bsz = len(batch)
    max_L = max(r[0].shape[0] for r in batch)
    max_C = max(r[2].shape[0] for r in batch)

    s_cont = np.zeros((bsz, max_L, 56), dtype=np.float32)
    s_cats = np.zeros((bsz, max_L, 6), dtype=np.int64)
    s_mask = np.zeros((bsz, max_L), dtype=bool)
    c_feat = np.zeros((bsz, max_C, 62), dtype=np.float32)
    c_mask = np.zeros((bsz, max_C), dtype=bool)
    has_y = batch[0][3] is not None
    y_pad = np.zeros((bsz, max_C), dtype=np.float32) if has_y else None

    for i, (sc, sk, cf, y) in enumerate(batch):
        L = sc.shape[0]
        C = cf.shape[0]
        s_cont[i, :L] = sc
        s_cats[i, :L] = sk
        s_mask[i, :L] = True
        c_feat[i, :C] = cf
        c_mask[i, :C] = True
        if has_y and y is not None and y_pad is not None:
            y_pad[i, :C] = y

    return (
        torch.from_numpy(s_cont),
        torch.from_numpy(s_cats),
        torch.from_numpy(s_mask),
        torch.from_numpy(c_feat),
        torch.from_numpy(c_mask),
        torch.from_numpy(y_pad) if y_pad is not None else None,
    )


@torch.no_grad()
def _predict_seq_records(
    model: HSTUBSTModel,
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    total_rows: int,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    preds = np.empty(total_rows, dtype=np.float32)
    cursor = 0
    for s in range(0, len(records), batch_size):
        batch = records[s : s + batch_size]
        sc, sk, sm, cf, cm, _ = _collate_seq_batch(batch)
        logits = model(sc, sk, sm, cf, cm).numpy()
        for i, (_, _, cf_i, _) in enumerate(batch):
            ln = cf_i.shape[0]
            preds[cursor : cursor + ln] = logits[i, :ln]
            cursor += ln
    assert cursor == total_rows
    return preds


def train_and_predict_seq_hstu(model_name: str = "seq_hstu", config: dict | None = None) -> None:
    t0 = time.perf_counter()
    cfg = config or {}
    torch.manual_seed(int(cfg.get("seed", 2027)))
    rng = np.random.default_rng(int(cfg.get("seed", 2027)))

    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(cfg.get("epochs", 10))
    batch_size = int(cfg.get("batch_size", 64))
    lr = float(cfg.get("lr", 1.5e-3))

    train_records = []
    for sname in TRAIN_SLICES:
        d = _prepare_slice_sequence_data(sname)
        for r in d["records"]:
            if r[3] is not None and r[3].sum() > 0:
                train_records.append(r)
        del d
        gc.collect()

    val_data = _prepare_slice_sequence_data(VAL_SLICE)
    val_records = val_data["records"]
    val_keys = val_data["ltr_keys"]
    val_split_dir = _slice_split_dir(VAL_SLICE)

    model = HSTUBSTModel(emb_dim=48, seq_stat_dim=8, cand_extra_dim=6, d_model=int(cfg.get("d_model", 96)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_ndcg = -1.0
    best_state = None
    best_val_preds = None

    print(f"[{model_name}] train_pos_queries={len(train_records)} val_queries={len(val_records)}", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_records))
        tot_loss = 0.0
        nb = 0
        t_ep = time.perf_counter()
        for s in range(0, len(order), batch_size):
            batch = [train_records[i] for i in order[s : s + batch_size]]
            sc, sk, sm, cf, cm, y = _collate_seq_batch(batch)
            opt.zero_grad(set_to_none=True)
            logits = model(sc, sk, sm, cf, cm)
            loss = listnet_bce_loss(logits, y, cm, bce_weight=0.3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()

        val_preds = _predict_seq_records(model, val_records, val_keys.height)
        val_ndcg = _eval_ndcg10_df(val_keys, val_preds, val_split_dir)
        marker = ""
        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_preds = val_preds
            marker = " *BEST*"
        print(
            f"  ep {ep:02d}/{epochs} | loss={tot_loss/max(1,nb):.4f} | "
            f"val_m9 pos NDCG@10={val_ndcg:.6f}{marker} ({time.perf_counter() - t_ep:.1f}s)",
            flush=True,
        )

    assert best_state is not None and best_val_preds is not None
    model.load_state_dict(best_state)
    torch.save(best_state, model_dir / "model.pt")
    _save_cand_preds(model_name, VAL_SLICE, val_keys, best_val_preds)
    del train_records, val_records, val_data, val_keys
    gc.collect()

    for sname in ("dev1", "dev2"):
        sd = _prepare_slice_sequence_data(sname)
        preds = _predict_seq_records(model, sd["records"], sd["ltr_keys"].height)
        _save_cand_preds(model_name, sname, sd["ltr_keys"], preds)
        del sd, preds
        gc.collect()

    (model_dir / "meta.json").write_text(
        json.dumps({"model_name": model_name, "val_m9_ndcg10_pos": best_ndcg, "elapsed_seconds": time.perf_counter() - t0}, indent=2)
    )
    print(f"[{model_name}] finished best val_m9 NDCG@10={best_ndcg:.6f} in {time.perf_counter() - t0:.1f}s", flush=True)
