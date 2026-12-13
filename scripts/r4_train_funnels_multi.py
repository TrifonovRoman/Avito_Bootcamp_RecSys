"""Train CatBoost & XGBoost Funnel models (P(view) * P(contact|view)) on the 130-feature expanded pool."""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "6"
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from growth_compare import evaluate, interval

from recsys.data import CACHE, ROOT

ART = ROOT / "artifacts"
POOL_DIR = ART / "round4/pool_cache"
DEST = ART / "round4/funnels_multi"
TRAIN_SLICES = ["train_m13", "train_m12", "train_m11", "train_m10"]
VAL_SLICE = "val_m9"
DEV_SLICES = ["dev1", "dev2"]
KEYS = ["request_id", "item_id"]
Q, I = KEYS
SEED = 2027
NEG_MOD = 10


def split_dir(name: str) -> Path:
    return (CACHE if name.startswith("dev") else ART / "train_splits") / name


def adjust_prior(prob: np.ndarray, neg_factor: float) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p)) - math.log(neg_factor)
    return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    print("[r4_funnels] Loading val_m9...", flush=True)
    val_df = pl.read_parquet(POOL_DIR / f"{VAL_SLICE}.parquet").sort(KEYS)
    feature_cols = [c for c in val_df.columns if c not in (Q, I, "label", "viewed")]
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val_c = val_df["label"].to_numpy().astype(np.int32)
    y_val_v = val_df["viewed"].to_numpy().astype(np.int32)
    val_keys = val_df.select(KEYS)
    del val_df
    gc.collect()

    print("[r4_funnels] Loading 4 train slices...", flush=True)
    dfs = []
    for s in TRAIN_SLICES:
        sdf = pl.read_parquet(POOL_DIR / f"{s}.parquet")
        assert [c for c in sdf.columns if c not in (Q, I, "label", "viewed")] == feature_cols
        dfs.append(sdf)
    train_df = pl.concat(dfs)
    del dfs
    gc.collect()

    X_tr = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr_c = train_df["label"].to_numpy().astype(np.int32)
    y_tr_v = train_df["viewed"].to_numpy().astype(np.int32)
    tr_hash_keep = (
        train_df.select((pl.struct(KEYS).hash(seed=SEED + 31) % NEG_MOD == 0).alias("k"))["k"].to_numpy()
    )
    del train_df
    gc.collect()

    # Exact subsampling masks & prior factors (zero selection bias!)
    view_keep = (y_tr_v == 1) | (y_tr_c == 1) | tr_hash_keep
    neg_view_factor = float(
        ((y_tr_v == 0) & (y_tr_c == 0)).sum()
        / max(((y_tr_v == 0) & (y_tr_c == 0) & tr_hash_keep).sum(), 1)
    )
    v_tr = y_tr_v == 1
    v_val = y_val_v == 1
    nv_all = y_tr_v == 0
    nv_tr = nv_all & ((y_tr_c == 1) | tr_hash_keep)
    neg_nv_factor = float(
        (nv_all & (y_tr_c == 0)).sum()
        / max((nv_all & (y_tr_c == 0) & tr_hash_keep).sum(), 1)
    )
    nv_val = y_val_v == 0

    X_tr_v, y_tr_v_sub = X_tr[view_keep], y_tr_v[view_keep]
    X_tr_cv, y_tr_cv = X_tr[v_tr], y_tr_c[v_tr]
    X_tr_cnv, y_tr_cnv = X_tr[nv_tr], y_tr_c[nv_tr]
    del X_tr, y_tr_c, y_tr_v, tr_hash_keep, view_keep, v_tr, nv_all, nv_tr
    gc.collect()

    print(
        f"[r4_funnels] subsets: view={len(y_tr_v_sub)} cv={len(y_tr_cv)} cnv={len(y_tr_cnv)} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # ---- Family 1: XGBoost Hist Funnel ----
    xgb_base = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": 128,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "reg_lambda": 12.0,
        "reg_alpha": 1.0,
        "min_child_weight": 50,
        "n_jobs": 6,
        "random_state": SEED,
        "early_stopping_rounds": 50,
    }
    print("[r4_funnels] Training xgb_view...", flush=True)
    xv = xgb.XGBClassifier(n_estimators=1200, max_depth=6, **xgb_base)
    xv.fit(X_tr_v, y_tr_v_sub, eval_set=[(X_val, y_val_v)], verbose=100)
    xv.save_model(str(DEST / "xgb_view.ubj"))

    print("[r4_funnels] Training xgb_contact_given_view...", flush=True)
    xcv = xgb.XGBClassifier(n_estimators=1000, max_depth=5, **xgb_base)
    xcv.fit(X_tr_cv, y_tr_cv, eval_set=[(X_val[v_val], y_val_c[v_val])], verbose=100)
    xcv.save_model(str(DEST / "xgb_cv.ubj"))

    print("[r4_funnels] Training xgb_contact_given_noview...", flush=True)
    xcnv = xgb.XGBClassifier(n_estimators=600, max_depth=4, **xgb_base)
    xcnv.fit(X_tr_cnv, y_tr_cnv, eval_set=[(X_val[nv_val], y_val_c[nv_val])], verbose=100)
    xcnv.save_model(str(DEST / "xgb_cnv.ubj"))

    # ---- Family 2: CatBoost Oblivious-Tree Funnel ----
    cb_base = {
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "l2_leaf_reg": 12.0,
        "rsm": 0.65,
        "random_seed": SEED + 7,
        "thread_count": 6,
        "verbose": 100,
    }
    print("[r4_funnels] Training cb_view...", flush=True)
    cbv = CatBoostClassifier(iterations=1400, learning_rate=0.06, depth=6, **cb_base)
    cbv.fit(Pool(X_tr_v, y_tr_v_sub), eval_set=Pool(X_val, y_val_v), early_stopping_rounds=70)
    cbv.save_model(str(DEST / "cb_view.cbm"))

    print("[r4_funnels] Training cb_contact_given_view...", flush=True)
    cbcv = CatBoostClassifier(iterations=1200, learning_rate=0.05, depth=6, **cb_base)
    cbcv.fit(Pool(X_tr_cv, y_tr_cv), eval_set=Pool(X_val[v_val], y_val_c[v_val]), early_stopping_rounds=70)
    cbcv.save_model(str(DEST / "cb_cv.cbm"))

    print("[r4_funnels] Training cb_contact_given_noview...", flush=True)
    cbcnv = CatBoostClassifier(iterations=700, learning_rate=0.05, depth=5, **cb_base)
    cbcnv.fit(Pool(X_tr_cnv, y_tr_cnv), eval_set=Pool(X_val[nv_val], y_val_c[nv_val]), early_stopping_rounds=50)
    cbcnv.save_model(str(DEST / "cb_cnv.cbm"))

    del X_tr_v, y_tr_v_sub, X_tr_cv, y_tr_cv, X_tr_cnv, y_tr_cnv
    gc.collect()

    def predict_all(X: np.ndarray) -> dict[str, np.ndarray]:
        xpv = adjust_prior(xv.predict_proba(X)[:, 1], neg_view_factor)
        xpcv = np.clip(xcv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        xpcnv = adjust_prior(xcnv.predict_proba(X)[:, 1], neg_nv_factor)
        xf = (xpv * xpcv + (1.0 - xpv) * xpcnv).astype(np.float32)

        cpv = adjust_prior(cbv.predict_proba(X)[:, 1], neg_view_factor)
        cpcv = np.clip(cbcv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        cpcnv = adjust_prior(cbcnv.predict_proba(X)[:, 1], neg_nv_factor)
        cf = (cpv * cpcv + (1.0 - cpv) * cpcnv).astype(np.float32)
        return {
            "r4_xgb_view": xpv,
            "r4_xgb_funnel": xf,
            "r4_cb_view": cpv,
            "r4_cb_funnel": cf,
        }

    val_preds = predict_all(X_val)
    val_keys.with_columns([pl.Series(k, v) for k, v in val_preds.items()]).write_parquet(
        DEST / "val_m9.parquet"
    )
    del X_val, val_preds
    gc.collect()

    report: dict[str, object] = {}
    for s in DEV_SLICES:
        sdf = pl.read_parquet(POOL_DIR / f"{s}.parquet").sort(KEYS)
        preds = predict_all(sdf.select(feature_cols).to_numpy().astype(np.float32))
        out = sdf.select(KEYS).with_columns([pl.Series(k, v) for k, v in preds.items()])
        out.write_parquet(DEST / f"{s}.parquet")

        targets = pl.read_parquet(split_dir(s) / "targets.parquet").select(KEYS).unique()
        base_keys_df = (
            pl.scan_parquet(ART / f"ltr_cache/{s}.parquet")
            .select(KEYS)
            .join(out.select(Q).unique().lazy(), on=Q, how="semi")
            .collect(engine="streaming")
        )
        sr_path = ART / f"ltr_preds/setrank_v2/{s}.parquet"
        ref_sr = None
        if sr_path.exists():
            base_sr = (
                pl.read_parquet(sr_path, columns=KEYS + ["score"])
                .join(out.select(Q).unique(), on=Q, how="semi")
                .rename({"score": "setrank_v2"})
            )
            ref_sr = evaluate(base_sr, s, "setrank_v2")
        out_eval = out.join(base_keys_df.with_columns(in_base=pl.lit(True)), on=KEYS, how="left")
        res = {}
        for m in ["r4_xgb_funnel", "r4_cb_funnel", "r4_xgb_view", "r4_cb_view"]:
            perf = evaluate(out_eval, s, m)
            top10 = out_eval.sort([Q, m, I], descending=[False, True, False]).group_by(Q).head(10)
            hits = top10.join(targets, on=KEYS, how="semi")
            entry = {
                "ndcg": float(perf["ndcg"].mean()),
                "r100": float(perf["r100"].mean()),
                "hits10": len(hits),
                "extra_hits10": int(hits["in_base"].null_count()),
                "extra_slots10": int(top10["in_base"].null_count()),
            }
            if ref_sr is not None:
                d_sr = (perf["ndcg"] - ref_sr["ndcg"]).to_numpy()
                entry.update(
                    {
                        "delta_vs_sr": float(d_sr.mean()),
                        "ci_vs_sr": interval(d_sr, perf["user_id"].to_numpy()),
                    }
                )
            res[m] = entry
            print(
                f"{s} {m:15s} ndcg={res[m]['ndcg']:.5f} r100={res[m]['r100']:.5f} "
                f"hits10={res[m]['hits10']} (ex={res[m]['extra_hits10']}/{res[m]['extra_slots10']})",
                flush=True,
            )
        report[s] = res

    report["seconds"] = time.perf_counter() - t0
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"[r4_funnels] Done in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
