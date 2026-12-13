"""Train CatBoost oblivious-tree Logloss ranker on the full 130-feature expanded pool."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from growth_compare import evaluate, interval

from recsys.data import CACHE, ROOT

ART = ROOT / "artifacts"
POOL_DIR = ART / "round4/pool_cache"
DEST = ART / "round4/catboost"
TRAIN_SLICES = ["train_m13", "train_m12", "train_m11", "train_m10"]
VAL_SLICE = "val_m9"
DEV_SLICES = ["dev1", "dev2"]
KEYS = ["request_id", "item_id"]
Q, I = KEYS
SEED = 2027
NEG_MOD = 4  # keep 100% contacts + uniform 25% of all negatives (no selection bias!)


def split_dir(name: str) -> Path:
    return (CACHE if name.startswith("dev") else ART / "train_splits") / name


def main() -> None:
    t0 = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    val_df = pl.read_parquet(POOL_DIR / f"{VAL_SLICE}.parquet").sort(KEYS)
    feature_cols = [c for c in val_df.columns if c not in (Q, I, "label", "viewed")]
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val = val_df["label"].to_numpy().astype(np.int32)
    val_keys = val_df.select(KEYS)
    del val_df
    gc.collect()

    dfs = []
    for s in TRAIN_SLICES:
        sdf = (
            pl.read_parquet(POOL_DIR / f"{s}.parquet")
            .filter(
                (pl.col("label") == 1)
                | (pl.struct(KEYS).hash(seed=SEED + 19) % NEG_MOD == 0)
            )
        )
        assert [c for c in sdf.columns if c not in (Q, I, "label", "viewed")] == feature_cols
        dfs.append(sdf)
    train_df = pl.concat(dfs)
    del dfs
    gc.collect()

    X_tr = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr = train_df["label"].to_numpy().astype(np.int32)
    del train_df
    gc.collect()
    print(f"[r4_catboost] train rows={len(y_tr)} pos={y_tr.sum()} val rows={len(y_val)}", flush=True)

    cb = CatBoostClassifier(
        iterations=1600,
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=12.0,
        rsm=0.65,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=SEED,
        thread_count=6,
        verbose=100,
    )
    cb.fit(Pool(X_tr, y_tr), eval_set=Pool(X_val, y_val), early_stopping_rounds=80)
    cb.save_model(str(DEST / "model.cbm"))
    del X_tr, y_tr
    gc.collect()

    val_sc = cb.predict_proba(X_val)[:, 1].astype(np.float32)
    val_keys.with_columns(pl.Series("r4_catboost", val_sc)).write_parquet(DEST / "val_m9.parquet")
    del X_val, y_val, val_sc
    gc.collect()

    report: dict[str, object] = {}
    for s in DEV_SLICES:
        sdf = pl.read_parquet(POOL_DIR / f"{s}.parquet").sort(KEYS)
        sc = cb.predict_proba(sdf.select(feature_cols).to_numpy().astype(np.float32))[:, 1].astype(np.float32)
        out = sdf.select(KEYS).with_columns(pl.Series("r4_catboost", sc))
        out.write_parquet(DEST / f"{s}.parquet")

        targets = pl.read_parquet(split_dir(s) / "targets.parquet").select(KEYS).unique()
        base_sr = (
            pl.read_parquet(ART / f"ltr_preds/setrank_v2/{s}.parquet", columns=KEYS + ["score"])
            .join(out.select(Q).unique(), on=Q, how="semi")
            .rename({"score": "setrank_v2"})
        )
        ref_sr = evaluate(base_sr, s, "setrank_v2")
        out_eval = out.join(base_sr.select(KEYS).with_columns(in_base=pl.lit(True)), on=KEYS, how="left")
        perf = evaluate(out_eval, s, "r4_catboost")
        top10 = out_eval.sort([Q, "r4_catboost", I], descending=[False, True, False]).group_by(Q).head(10)
        hits = top10.join(targets, on=KEYS, how="semi")
        d_sr = (perf["ndcg"] - ref_sr["ndcg"]).to_numpy()
        report[s] = {
            "ndcg": float(perf["ndcg"].mean()),
            "r100": float(perf["r100"].mean()),
            "hits10": len(hits),
            "extra_hits10": int(hits["in_base"].null_count()),
            "extra_slots10": int(top10["in_base"].null_count()),
            "delta_vs_sr": float(d_sr.mean()),
            "ci_vs_sr": interval(d_sr, perf["user_id"].to_numpy()),
        }
        print(f"{s} r4_catboost {report[s]}", flush=True)

    report["seconds"] = time.perf_counter() - t0
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"[r4_catboost] Done in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
