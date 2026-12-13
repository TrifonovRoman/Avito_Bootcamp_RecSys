"""Multi-task SetRank Transformer (Contact + View auxiliary head) on full 176-feature LTR v2."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import polars as pl
import torch
from growth_compare import evaluate, interval
from torch import nn

from recsys.data import CACHE, DAY, ROOT, TIME, raw
from recsys.ltr.neural_rerank import fit_scaler, listnet_bce_loss, transform_features
from recsys.ltr.train_gbdt import _clip_age_features, _eval_ndcg10_df

torch.set_num_threads(4)

ART = ROOT / "artifacts"
LTR_V2 = ART / "ltr_cache_v2"
DEST = ART / "round3/setrank_mt"
TRAIN_SLICES = ["train_m14", "train_m13", "train_m12", "train_m11", "train_m10"]
VAL_SLICE = "val_m9"
DEV_SLICES = ["dev1", "dev2"]
KEYS = ["request_id", "item_id"]
SEED = 2027


def split_dir(name: str) -> Path:
    return (CACHE if name.startswith("dev") else ART / "train_splits") / name


def future_view_pairs(name: str, req: pl.DataFrame) -> pl.DataFrame:
    cutoff = int(json.loads((split_dir(name) / "manifest.json").read_text())["cutoff_us"])
    return (
        pl.scan_parquet(raw("history"))
        .filter(
            (pl.col(TIME) > cutoff)
            & (pl.col(TIME) <= cutoff + DAY)
            & (pl.col("event_type") == "view")
        )
        .select("user_id", "item_id")
        .join(req.lazy().select("user_id").unique(), on="user_id", how="semi")
        .unique()
        .with_columns(pl.lit(1, dtype=pl.UInt8).alias("viewed"))
        .collect(engine="streaming")
    )


def load_v2_slice(
    name: str,
    *,
    positive_requests_only: bool = False,
    with_view_label: bool = True,
) -> tuple[pl.DataFrame, list[str]]:
    d = split_dir(name)
    req = pl.read_parquet(d / "requests.parquet")
    if positive_requests_only:
        pos_q = pl.read_parquet(d / "targets.parquet").select("request_id").unique()
        req = req.join(pos_q, on="request_id", how="semi")
        df = (
            pl.scan_parquet(LTR_V2 / f"{name}.parquet")
            .join(pos_q.lazy(), on="request_id", how="semi")
            .collect(engine="streaming")
        )
    else:
        df = pl.read_parquet(LTR_V2 / f"{name}.parquet")

    df = df.sort(["request_id", "item_id"], maintain_order=True)
    df = _clip_age_features(df)
    feature_cols = [c for c in df.columns if c not in ("request_id", "item_id", "label")]

    if with_view_label:
        views = future_view_pairs(name, req)
        df = (
            df.join(req.select("request_id", "user_id"), on="request_id", how="left")
            .join(views, on=["user_id", "item_id"], how="left")
            .drop("user_id")
            .with_columns(pl.col("viewed").fill_null(0).cast(pl.UInt8))
        )
    return df, feature_cols


class MultiTaskSetRank(nn.Module):
    """Cross-candidate Transformer with shared encoder + Contact & View heads."""

    def __init__(self, in_dim: int, d_model: int = 128, nhead: int = 4, dropout: float = 0.18):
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
        self.contact_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        self.view_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h0 = self.input_proj(x)
        h = self.encoder(h0, src_key_padding_mask=~valid_mask)
        feat = h + h0
        return self.contact_head(feat).squeeze(-1), self.view_head(feat).squeeze(-1)


def pack_queries_mt(
    req_ids: np.ndarray,
    X: np.ndarray,
    y_c: np.ndarray | None,
    y_v: np.ndarray | None,
    *,
    keep_any_pos: bool = False,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]:
    _, first_idx, counts = np.unique(req_ids, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    starts = first_idx[order]
    lens = counts[order]
    queries = []
    for s, ln in zip(starts, lens):
        e = s + ln
        if (
            keep_any_pos
            and y_c is not None
            and y_v is not None
            and y_c[s:e].sum() == 0
            and y_v[s:e].sum() == 0
        ):
            continue
        queries.append(
            (X[s:e], y_c[s:e] if y_c is not None else None, y_v[s:e] if y_v is not None else None)
        )
    return queries


def collate_mt(
    batch: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    bsz = len(batch)
    max_len = max(x.shape[0] for x, _, _ in batch)
    dim = batch[0][0].shape[1]
    X_pad = np.zeros((bsz, max_len, dim), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=bool)
    has_y = batch[0][1] is not None
    yc_pad = np.zeros((bsz, max_len), dtype=np.float32) if has_y else None
    yv_pad = np.zeros((bsz, max_len), dtype=np.float32) if has_y else None
    for i, (x, yc, yv) in enumerate(batch):
        ln = x.shape[0]
        X_pad[i, :ln] = x
        mask[i, :ln] = True
        if has_y and yc is not None and yv is not None and yc_pad is not None and yv_pad is not None:
            yc_pad[i, :ln] = yc
            yv_pad[i, :ln] = yv
    return (
        torch.from_numpy(X_pad),
        torch.from_numpy(mask),
        torch.from_numpy(yc_pad) if yc_pad is not None else None,
        torch.from_numpy(yv_pad) if yv_pad is not None else None,
    )


@torch.no_grad()
def predict_mt(
    model: MultiTaskSetRank,
    queries: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]],
    total_rows: int,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    pc = np.empty(total_rows, dtype=np.float32)
    pv = np.empty(total_rows, dtype=np.float32)
    cursor = 0
    for s in range(0, len(queries), batch_size):
        batch = queries[s : s + batch_size]
        X_b, mask_b, _, _ = collate_mt(batch)
        lc, lv = model(X_b, mask_b)
        lc_np, lv_np = lc.numpy(), lv.numpy()
        for i, (x, _, _) in enumerate(batch):
            ln = x.shape[0]
            pc[cursor : cursor + ln] = lc_np[i, :ln]
            pv[cursor : cursor + ln] = lv_np[i, :ln]
            cursor += ln
    assert cursor == total_rows
    return pc, pv


def main() -> None:
    t0 = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    val_df, feature_cols = load_v2_slice(VAL_SLICE, positive_requests_only=False, with_view_label=False)
    tr_dfs = []
    for s in TRAIN_SLICES:
        sdf, fcols = load_v2_slice(s, positive_requests_only=False, with_view_label=True)
        assert fcols == feature_cols
        sdf = sdf.with_columns((pl.lit(f"{s}:") + pl.col("request_id")).alias("request_id"))
        tr_dfs.append(sdf)
    train_df = pl.concat(tr_dfs).sort(["request_id", "item_id"], maintain_order=True)
    del tr_dfs
    gc.collect()

    X_tr_raw = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr_c = train_df["label"].to_numpy().astype(np.float32)
    y_tr_v = train_df["viewed"].to_numpy().astype(np.float32)
    req_tr = train_df["request_id"].to_numpy()
    del train_df
    gc.collect()

    mean, std = fit_scaler(X_tr_raw)
    np.savez(DEST / "scaler.npz", mean=mean, std=std, feature_cols=np.asarray(feature_cols))
    X_tr_s = transform_features(X_tr_raw, mean, std)
    del X_tr_raw
    gc.collect()

    train_queries = pack_queries_mt(req_tr, X_tr_s, y_tr_c, y_tr_v, keep_any_pos=True)
    del X_tr_s, y_tr_c, y_tr_v, req_tr
    gc.collect()

    X_val_raw = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val_s = transform_features(X_val_raw, mean, std)
    req_val = val_df["request_id"].to_numpy()
    val_keys = val_df.select("request_id", "item_id", "label")
    val_rows = val_df.height
    del X_val_raw, val_df
    gc.collect()

    val_queries = pack_queries_mt(req_val, X_val_s, None, None, keep_any_pos=False)
    del X_val_s, req_val
    gc.collect()

    model = MultiTaskSetRank(len(feature_cols), d_model=128, nhead=4, dropout=0.18)
    epochs = 8
    batch_size = 64
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    val_split_dir = split_dir(VAL_SLICE)

    print(
        f"[r3_setrank_mt] train_queries={len(train_queries)} val_queries={len(val_queries)} "
        f"dim={len(feature_cols)} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    top_ckpts: list[tuple[float, dict[str, torch.Tensor]]] = []
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_queries))
        tot_loss = 0.0
        n_b = 0
        t_ep = time.perf_counter()
        for s in range(0, len(order), batch_size):
            batch = [train_queries[i] for i in order[s : s + batch_size]]
            X_b, mask_b, yc_b, yv_b = collate_mt(batch)
            assert yc_b is not None and yv_b is not None
            opt.zero_grad(set_to_none=True)
            lc, lv = model(X_b, mask_b)
            loss_c = listnet_bce_loss(lc, yc_b, mask_b, bce_weight=0.3)
            loss_v = listnet_bce_loss(lv, yv_b, mask_b, bce_weight=0.3)
            loss = loss_c + 0.35 * loss_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        pc_val, _ = predict_mt(model, val_queries, val_rows)
        val_ndcg = _eval_ndcg10_df(val_keys, pc_val, val_split_dir)
        state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        top_ckpts.append((val_ndcg, state))
        top_ckpts.sort(key=lambda x: -x[0])
        top_ckpts = top_ckpts[:3]
        print(
            f"[r3_setrank_mt] ep {ep}/{epochs} loss={tot_loss / max(n_b, 1):.4f} "
            f"val_ndcg10={val_ndcg:.6f} ({time.perf_counter() - t_ep:.1f}s)",
            flush=True,
        )

    # Top-3 SWA
    swa_state = {
        k: sum(st[k].float() for _, st in top_ckpts) / len(top_ckpts)
        for k in top_ckpts[0][1]
    }
    model.load_state_dict(swa_state)
    pc_val, pv_val = predict_mt(model, val_queries, val_rows)
    swa_ndcg = _eval_ndcg10_df(val_keys, pc_val, val_split_dir)
    print(f"[r3_setrank_mt] top3_swa val_ndcg10={swa_ndcg:.6f} (best_single={top_ckpts[0][0]:.6f})", flush=True)
    if swa_ndcg < top_ckpts[0][0]:
        model.load_state_dict(top_ckpts[0][1])
        pc_val, pv_val = predict_mt(model, val_queries, val_rows)

    torch.save(model.state_dict(), DEST / "model.pt")
    val_keys.select(KEYS).with_columns(
        pl.Series("score", pc_val),
        pl.Series("view_score", pv_val),
    ).write_parquet(DEST / "val_m9.parquet")

    report: dict[str, dict] = {"val_ndcg10": float(max(swa_ndcg, top_ckpts[0][0]))}
    for s in DEV_SLICES:
        sdf, _ = load_v2_slice(s, positive_requests_only=True, with_view_label=False)
        X_s = transform_features(sdf.select(feature_cols).to_numpy().astype(np.float32), mean, std)
        qs = pack_queries_mt(sdf["request_id"].to_numpy(), X_s, None, None, keep_any_pos=False)
        pc, pv = predict_mt(model, qs, sdf.height)
        out = sdf.select(KEYS).with_columns(
            pl.Series("score", pc),
            pl.Series("view_score", pv),
        )
        out.write_parquet(DEST / f"{s}.parquet")

        base_sr = (
            pl.read_parquet(ART / f"ltr_preds/setrank_v2/{s}.parquet", columns=KEYS + ["score"])
            .join(out.select("request_id").unique(), on="request_id", how="semi")
            .rename({"score": "setrank_v2"})
        )
        joined = out.join(base_sr, on=KEYS, how="inner")
        ref = evaluate(joined, s, "setrank_v2")
        perf = evaluate(joined, s, "score")
        delta = (perf["ndcg"] - ref["ndcg"]).to_numpy()
        report[s] = {
            "ndcg": float(perf["ndcg"].mean()),
            "r100": float(perf["r100"].mean()),
            "hits10": int(perf["hits"].sum()),
            "delta_vs_sr": float(delta.mean()),
            "ci_vs_sr": interval(delta, perf["user_id"].to_numpy()),
        }
        print(f"{s} setrank_mt {report[s]}", flush=True)

    report["seconds"] = time.perf_counter() - t0
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"[r3_setrank_mt] Done in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
