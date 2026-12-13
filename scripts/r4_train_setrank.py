"""Train Expanded-Pool Cross-Candidate SetRank Transformer on the full 130-feature pool."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
import torch
from growth_compare import evaluate, interval
from torch import nn

from recsys.data import CACHE, ROOT
from recsys.ltr.neural_rerank import fit_scaler, listnet_bce_loss, transform_features
from recsys.ltr.train_gbdt import _eval_ndcg10_df

torch.set_num_threads(4)

ART = ROOT / "artifacts"
POOL_DIR = ART / "round4/pool_cache"
DEST = ART / "round4/setrank"
TRAIN_SLICES = ["train_m13", "train_m12", "train_m11", "train_m10"]
VAL_SLICE = "val_m9"
DEV_SLICES = ["dev1", "dev2"]
KEYS = ["request_id", "item_id"]
Q, I = KEYS
SEED = 2027
TRAIN_MAX_LEN = 220


def split_dir(name: str) -> Path:
    return (CACHE if name.startswith("dev") else ART / "train_splits") / name


class ExpandedSetRank(nn.Module):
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


def pack_train_queries(
    req_ids: np.ndarray,
    X: np.ndarray,
    y_c: np.ndarray,
    y_v: np.ndarray,
    rrf_ext: np.ndarray,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Keep all positives/views + top hard negatives by rrf_ext + random tail negatives up to TRAIN_MAX_LEN."""
    _, first_idx, counts = np.unique(req_ids, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    starts = first_idx[order]
    lens = counts[order]
    queries = []
    for s, ln in zip(starts, lens):
        e = s + ln
        yc = y_c[s:e]
        yv = y_v[s:e]
        if yc.sum() == 0:
            continue
        if ln <= TRAIN_MAX_LEN:
            queries.append((X[s:e], yc, yv))
            continue
        pos = np.flatnonzero(yc > 0)
        neg = np.flatnonzero(yc == 0)
        rem = TRAIN_MAX_LEN - len(pos)
        if rem <= 0:
            keep_idx = pos[:TRAIN_MAX_LEN]
        else:
            # Top 170 hardest negatives by rrf_ext (observable at T) + uniform random tail negatives
            n_hard = min(len(neg), int(rem * 0.78))
            neg_scores = rrf_ext[s:e][neg]
            hard_order = np.argsort(-neg_scores)
            hard_idx = neg[hard_order[:n_hard]]
            tail = neg[hard_order[n_hard:]]
            n_rand = min(len(tail), rem - len(hard_idx))
            rand_idx = rng.choice(tail, size=n_rand, replace=False) if n_rand > 0 else np.empty(0, dtype=np.int64)
            keep_idx = np.sort(np.concatenate([pos, hard_idx, rand_idx]))
        queries.append((X[s + keep_idx], yc[keep_idx], yv[keep_idx]))
    return queries


def pack_eval_queries(req_ids: np.ndarray, X: np.ndarray) -> list[np.ndarray]:
    _, first_idx, counts = np.unique(req_ids, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    return [X[s : s + ln] for s, ln in zip(first_idx[order], counts[order])]


def collate_train(
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    max_len = max(x.shape[0] for x, _, _ in batch)
    dim = batch[0][0].shape[1]
    X_pad = np.zeros((bsz, max_len, dim), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=bool)
    yc_pad = np.zeros((bsz, max_len), dtype=np.float32)
    yv_pad = np.zeros((bsz, max_len), dtype=np.float32)
    for i, (x, yc, yv) in enumerate(batch):
        ln = x.shape[0]
        X_pad[i, :ln] = x
        mask[i, :ln] = True
        yc_pad[i, :ln] = yc
        yv_pad[i, :ln] = yv
    return (
        torch.from_numpy(X_pad),
        torch.from_numpy(mask),
        torch.from_numpy(yc_pad),
        torch.from_numpy(yv_pad),
    )


@torch.no_grad()
def predict_eval(
    model: ExpandedSetRank,
    queries: list[np.ndarray],
    total_rows: int,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    pc = np.empty(total_rows, dtype=np.float32)
    pv = np.empty(total_rows, dtype=np.float32)
    cursor = 0
    for s in range(0, len(queries), batch_size):
        batch = queries[s : s + batch_size]
        bsz = len(batch)
        max_len = max(x.shape[0] for x in batch)
        dim = batch[0].shape[1]
        X_pad = np.zeros((bsz, max_len, dim), dtype=np.float32)
        mask = np.zeros((bsz, max_len), dtype=bool)
        for i, x in enumerate(batch):
            ln = x.shape[0]
            X_pad[i, :ln] = x
            mask[i, :ln] = True
        lc, lv = model(torch.from_numpy(X_pad), torch.from_numpy(mask))
        lc_np, lv_np = lc.numpy(), lv.numpy()
        for i, x in enumerate(batch):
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

    val_df = pl.read_parquet(POOL_DIR / f"{VAL_SLICE}.parquet").sort(KEYS)
    feature_cols = [c for c in val_df.columns if c not in (Q, I, "label", "viewed")]

    dfs = []
    for s in TRAIN_SLICES:
        sdf = pl.read_parquet(POOL_DIR / f"{s}.parquet").with_columns(
            (pl.lit(f"{s}:") + pl.col(Q)).alias(Q)
        )
        assert [c for c in sdf.columns if c not in (Q, I, "label", "viewed")] == feature_cols
        dfs.append(sdf)
    train_df = pl.concat(dfs).sort(KEYS)
    del dfs
    gc.collect()

    X_tr_raw = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr_c = train_df["label"].to_numpy().astype(np.float32)
    y_tr_v = train_df["viewed"].to_numpy().astype(np.float32)
    rrf_ext_tr = train_df["rrf_ext"].to_numpy().astype(np.float32)
    req_tr = train_df[Q].to_numpy()
    del train_df
    gc.collect()

    mean, std = fit_scaler(X_tr_raw)
    np.savez(DEST / "scaler.npz", mean=mean, std=std, feature_cols=np.asarray(feature_cols))
    X_tr_s = transform_features(X_tr_raw, mean, std)
    del X_tr_raw
    gc.collect()

    train_queries = pack_train_queries(req_tr, X_tr_s, y_tr_c, y_tr_v, rrf_ext_tr, rng)
    del X_tr_s, y_tr_c, y_tr_v, rrf_ext_tr, req_tr
    gc.collect()

    X_val_raw = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val_s = transform_features(X_val_raw, mean, std)
    req_val = val_df[Q].to_numpy()
    val_keys = val_df.select(Q, I, "label")
    val_rows = val_df.height
    del X_val_raw, val_df
    gc.collect()

    val_queries = pack_eval_queries(req_val, X_val_s)
    del X_val_s, req_val
    gc.collect()

    model = ExpandedSetRank(len(feature_cols), d_model=128, nhead=4, dropout=0.18)
    epochs = 8
    batch_size = 48
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    val_sdir = split_dir(VAL_SLICE)

    print(
        f"[r4_setrank] train_queries={len(train_queries)} val_queries={len(val_queries)} "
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
            X_b, mask_b, yc_b, yv_b = collate_train(batch)
            opt.zero_grad(set_to_none=True)
            lc, lv = model(X_b, mask_b)
            loss = listnet_bce_loss(lc, yc_b, mask_b, bce_weight=0.3) + 0.25 * listnet_bce_loss(
                lv, yv_b, mask_b, bce_weight=0.3
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        pc_val, _ = predict_eval(model, val_queries, val_rows)
        val_ndcg = _eval_ndcg10_df(val_keys, pc_val, val_sdir)
        state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        top_ckpts.append((val_ndcg, state))
        top_ckpts.sort(key=lambda x: -x[0])
        top_ckpts = top_ckpts[:3]
        print(
            f"[r4_setrank] ep {ep}/{epochs} loss={tot_loss / max(n_b, 1):.4f} "
            f"val_ndcg10={val_ndcg:.6f} ({time.perf_counter() - t_ep:.1f}s)",
            flush=True,
        )

    swa_state = {
        k: sum(st[k].float() for _, st in top_ckpts) / len(top_ckpts)
        for k in top_ckpts[0][1]
    }
    model.load_state_dict(swa_state)
    pc_val, pv_val = predict_eval(model, val_queries, val_rows)
    swa_ndcg = _eval_ndcg10_df(val_keys, pc_val, val_sdir)
    print(f"[r4_setrank] top3_swa val_ndcg10={swa_ndcg:.6f} (best_single={top_ckpts[0][0]:.6f})", flush=True)
    if swa_ndcg < top_ckpts[0][0]:
        model.load_state_dict(top_ckpts[0][1])
        pc_val, pv_val = predict_eval(model, val_queries, val_rows)

    torch.save(model.state_dict(), DEST / "model.pt")
    val_keys.select(KEYS).with_columns(
        pl.Series("r4_setrank", pc_val),
        pl.Series("r4_setrank_view", pv_val),
    ).write_parquet(DEST / "val_m9.parquet")

    report: dict[str, object] = {"val_ndcg10": float(max(swa_ndcg, top_ckpts[0][0]))}
    for s in DEV_SLICES:
        sdf = pl.read_parquet(POOL_DIR / f"{s}.parquet").sort(KEYS)
        X_s = transform_features(sdf.select(feature_cols).to_numpy().astype(np.float32), mean, std)
        qs = pack_eval_queries(sdf[Q].to_numpy(), X_s)
        pc, pv = predict_eval(model, qs, sdf.height)
        out = sdf.select(KEYS).with_columns(
            pl.Series("r4_setrank", pc),
            pl.Series("r4_setrank_view", pv),
        )
        out.write_parquet(DEST / f"{s}.parquet")

        targets = pl.read_parquet(split_dir(s) / "targets.parquet").select(KEYS).unique()
        base_keys_df = (
            pl.scan_parquet(ART / f"ltr_cache/{s}.parquet")
            .select(KEYS)
            .join(out.select(Q).unique().lazy(), on=Q, how="semi")
            .collect(engine="streaming")
        )
        sr_path = ART / f"ltr_preds/setrank_v2/{s}.parquet"
        et_path = ART / f"ltr_preds/lgbm_extratrees/{s}.parquet"
        ref_sr = ref_mix = None
        if sr_path.exists() and et_path.exists():
            base_sr = (
                pl.read_parquet(sr_path, columns=KEYS + ["score"])
                .join(out.select(Q).unique(), on=Q, how="semi")
                .rename({"score": "setrank_v2"})
            )
            base_et = (
                pl.read_parquet(et_path, columns=KEYS + ["score"])
                .join(out.select(Q).unique(), on=Q, how="semi")
                .rename({"score": "et_v1"})
            )
            base_mix = (
                base_sr.join(base_et, on=KEYS, how="inner")
                .with_columns(
                    mix=(
                        0.35
                        * (pl.col("setrank_v2") - pl.col("setrank_v2").mean().over(Q))
                        / (pl.col("setrank_v2").std(ddof=0).over(Q) + 1e-6)
                        + 0.65
                        * (pl.col("et_v1") - pl.col("et_v1").mean().over(Q))
                        / (pl.col("et_v1").std(ddof=0).over(Q) + 1e-6)
                    )
                )
                .select(KEYS + ["setrank_v2", "mix"])
            )
            ref_sr = evaluate(base_mix, s, "setrank_v2")
            ref_mix = evaluate(base_mix, s, "mix")

        out_eval = out.join(base_keys_df.with_columns(in_base=pl.lit(True)), on=KEYS, how="left")
        perf = evaluate(out_eval, s, "r4_setrank")
        top10 = out_eval.sort([Q, "r4_setrank", I], descending=[False, True, False]).group_by(Q).head(10)
        hits = top10.join(targets, on=KEYS, how="semi")
        entry = {
            "ndcg": float(perf["ndcg"].mean()),
            "r100": float(perf["r100"].mean()),
            "pool": float(perf["pool"].mean()),
            "hits10": len(hits),
            "extra_hits10": int(hits["in_base"].null_count()),
            "extra_slots10": int(top10["in_base"].null_count()),
        }
        if ref_sr is not None and ref_mix is not None:
            d_sr = (perf["ndcg"] - ref_sr["ndcg"]).to_numpy()
            d_mix = (perf["ndcg"] - ref_mix["ndcg"]).to_numpy()
            entry.update(
                {
                    "delta_vs_sr": float(d_sr.mean()),
                    "ci_vs_sr": interval(d_sr, perf["user_id"].to_numpy()),
                    "delta_vs_mix": float(d_mix.mean()),
                    "ci_vs_mix": interval(d_mix, perf["user_id"].to_numpy()),
                }
            )
        report[s] = entry
        print(f"{s} r4_setrank {report[s]}", flush=True)

    report["seconds"] = time.perf_counter() - t0
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"[r4_setrank] Done in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
