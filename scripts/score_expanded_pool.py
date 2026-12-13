"""Score expanded 320-candidate pool using already-trained multi-family v1 models."""

from __future__ import annotations

import argparse
import gc
import os
import time

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import numpy as np
import polars as pl

from recsys.data import ROOT
from recsys.ltr.train_gbdt import (
    MODELS_DIR,
    _eval_ndcg10_df,
    _save_cand_preds,
)

CACHE_320 = ROOT / "artifacts/ltr_cache_320"


def score_model_on_320(model_name: str, family: str) -> None:
    t0 = time.perf_counter()
    model_dir = MODELS_DIR / model_name
    out_name = f"{model_name}_pool320"

    val_df = pl.read_parquet(CACHE_320 / "val_m9.parquet").sort("request_id", maintain_order=True)
    feature_cols = [c for c in val_df.columns if c not in ("request_id", "item_id", "label")]

    if family == "lgbm":
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        predict_fn = lambda df: booster.predict(df.select(feature_cols).to_numpy().astype(np.float32))
    elif family == "xgb":
        import xgboost as xgb
        ranker = xgb.XGBRanker()
        ranker.load_model(str(model_dir / "model.ubj"))
        predict_fn = lambda df: ranker.predict(df.select(feature_cols).to_numpy().astype(np.float32))
    elif family == "catboost_binary":
        from catboost import CatBoostClassifier
        cb = CatBoostClassifier()
        cb.load_model(str(model_dir / "model.cbm"))
        predict_fn = lambda df: cb.predict_proba(df.select(feature_cols).to_numpy().astype(np.float32))[:, 1]
    elif family in ("setrank", "dcnv2"):
        import torch
        from recsys.ltr.neural_rerank import (
            DCNv2ListNet,
            SetRankTransformer,
            _pack_queries,
            predict_queries,
            transform_features,
        )
        sc = np.load(model_dir / "scaler.npz")
        mean, std = sc["mean"], sc["std"]
        in_dim = len(feature_cols)
        if family == "setrank":
            net: torch.nn.Module = SetRankTransformer(in_dim, d_model=128, nhead=4, dropout=0.15)
        else:
            net = DCNv2ListNet(in_dim, d_model=128, rank=32, dropout=0.15)
        net.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
        net.eval()

        def predict_fn(df: pl.DataFrame) -> np.ndarray:
            X = transform_features(df.select(feature_cols).to_numpy().astype(np.float32), mean, std)
            reqs = df["request_id"].to_numpy()
            qs, _ = _pack_queries(reqs, X, None, positive_queries_only=False)
            return predict_queries(net, qs, df.height, batch_size=128)
    else:
        raise ValueError(family)

    val_scores = np.asarray(predict_fn(val_df), dtype=np.float32)
    _save_cand_preds(out_name, "val_m9", val_df, val_scores)
    nd = _eval_ndcg10_df(
        val_df.select("request_id", "item_id", "label"),
        val_scores,
        ROOT / "artifacts/train_splits/val_m9",
    )
    print(f"[{out_name}] val_m9 pos NDCG@10 = {nd:.6f}", flush=True)
    del val_df, val_scores
    gc.collect()

    for sname in ("dev1", "dev2"):
        sdf = pl.read_parquet(CACHE_320 / f"{sname}.parquet").sort("request_id", maintain_order=True)
        sc_s = np.asarray(predict_fn(sdf), dtype=np.float32)
        _save_cand_preds(out_name, sname, sdf, sc_s)
        del sdf, sc_s
        gc.collect()

    print(f"[{out_name}] scored all 3 splits in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--family", required=True)
    args = p.parse_args()
    score_model_on_320(args.model, args.family)


if __name__ == "__main__":
    main()
