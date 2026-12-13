"""Train Fresh 7-Day Multi-Family Funnel Trio (m13..m6, early-stop val_m5) and validate on dev2 (-4d)."""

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

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from growth_compare import evaluate, interval

from recsys.data import CACHE, ROOT

ART = ROOT / "artifacts"
POOL_DIR = ART / "round4/pool_cache"
DEST = ART / "round5/fresh_trio"
TRAIN_SLICES = ["train_m13", "train_m12", "train_m11", "train_m10", "val_m9", "train_m7", "train_m6"]
VAL_SLICE = "val_m5"
KEYS = ["request_id", "item_id"]
Q, I = KEYS
SEED = 2027
NEG_MOD = 12


def adjust_prior(prob: np.ndarray, neg_factor: float) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p)) - math.log(neg_factor)
    return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    print("[r5_trio] Loading val_m5 (-5d)...", flush=True)
    val_df = pl.read_parquet(POOL_DIR / f"{VAL_SLICE}.parquet").sort(KEYS)
    feature_cols = [c for c in val_df.columns if c not in (Q, I, "label", "viewed")]
    assert len(feature_cols) == 130
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val_c = val_df["label"].to_numpy().astype(np.int32)
    y_val_v = val_df["viewed"].to_numpy().astype(np.int32)
    val_keys = val_df.select(KEYS)
    del val_df
    gc.collect()
    print(
        f"[r5_trio] val_m5 rows={len(y_val_c)} contacts={y_val_c.sum()} views={y_val_v.sum()}",
        flush=True,
    )

    # Stream-filter each of the 7 training slices to keep RAM tiny (~3 GB peak instead of 10 GB!)
    print("[r5_trio] Loading & subsampling 7 train slices (m13..m6)...", flush=True)
    v_parts, cv_parts, cnv_parts = [], [], []
    tot_v0_all = 0
    tot_v0_kept = 0
    tot_nv0_all = 0
    tot_nv0_kept = 0

    for s in TRAIN_SLICES:
        sdf = pl.read_parquet(POOL_DIR / f"{s}.parquet")
        assert [c for c in sdf.columns if c not in (Q, I, "label", "viewed")] == feature_cols
        keep_hash = (
            sdf.select((pl.struct(KEYS).hash(seed=SEED + 53) % NEG_MOD == 0).alias("k"))["k"].to_numpy()
        )
        yc = sdf["label"].to_numpy().astype(np.int32)
        yv = sdf["viewed"].to_numpy().astype(np.int32)

        v0_mask = (yv == 0) & (yc == 0)
        tot_v0_all += int(v0_mask.sum())
        tot_v0_kept += int((v0_mask & keep_hash).sum())

        nv0_mask = (yv == 0) & (yc == 0)
        tot_nv0_all += int(nv0_mask.sum())
        tot_nv0_kept += int((nv0_mask & keep_hash).sum())

        X_s = sdf.select(feature_cols).to_numpy().astype(np.float32)
        del sdf

        m_v = (yv == 1) | (yc == 1) | keep_hash
        v_parts.append((X_s[m_v], yv[m_v]))

        m_cv = yv == 1
        cv_parts.append((X_s[m_cv], yc[m_cv]))

        m_cnv = (yv == 0) & ((yc == 1) | keep_hash)
        cnv_parts.append((X_s[m_cnv], yc[m_cnv]))
        del X_s, yc, yv, keep_hash
        gc.collect()

    neg_view_factor = float(tot_v0_all / max(tot_v0_kept, 1))
    neg_nv_factor = float(tot_nv0_all / max(tot_nv0_kept, 1))

    X_tr_v = np.concatenate([p[0] for p in v_parts])
    y_tr_v = np.concatenate([p[1] for p in v_parts])
    del v_parts
    X_tr_cv = np.concatenate([p[0] for p in cv_parts])
    y_tr_cv = np.concatenate([p[1] for p in cv_parts])
    del cv_parts
    X_tr_cnv = np.concatenate([p[0] for p in cnv_parts])
    y_tr_cnv = np.concatenate([p[1] for p in cnv_parts])
    del cnv_parts
    gc.collect()

    v_val = y_val_v == 1
    nv_val = y_val_v == 0
    print(
        f"[r5_trio] 7-day subsets: view={len(y_tr_v)} (pos={y_tr_v.sum()}) "
        f"cv={len(y_tr_cv)} (pos={y_tr_cv.sum()}) cnv={len(y_tr_cnv)} (pos={y_tr_cnv.sum()}) "
        f"factor={neg_view_factor:.4f} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # ---- Family 1: LightGBM ExtraTrees Funnel ----
    lgb_base = {
        "extra_trees": True,
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.055,
        "min_data_in_leaf": 120,
        "feature_fraction": 0.60,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
        "lambda_l1": 1.0,
        "max_bin": 127,
        "force_col_wise": True,
        "num_threads": 6,
        "seed": SEED,
        "verbosity": -1,
    }
    print("[r5_trio] Training lgb_view...", flush=True)
    ds_tr = lgb.Dataset(X_tr_v, label=y_tr_v, free_raw_data=True)
    ds_va = lgb.Dataset(X_val, label=y_val_v, reference=ds_tr, free_raw_data=True)
    lgb_v = lgb.train(
        {**lgb_base, "num_leaves": 63},
        ds_tr,
        num_boost_round=1300,
        valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(100)],
    )
    lgb_v.save_model(str(DEST / "lgb_view.txt"))
    del ds_tr, ds_va
    gc.collect()

    print("[r5_trio] Training lgb_cv...", flush=True)
    ds_tr = lgb.Dataset(X_tr_cv, label=y_tr_cv, free_raw_data=True)
    ds_va = lgb.Dataset(X_val[v_val], label=y_val_c[v_val], reference=ds_tr, free_raw_data=True)
    lgb_cv = lgb.train(
        {**lgb_base, "num_leaves": 47},
        ds_tr,
        num_boost_round=1000,
        valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(100)],
    )
    lgb_cv.save_model(str(DEST / "lgb_cv.txt"))
    del ds_tr, ds_va
    gc.collect()

    print("[r5_trio] Training lgb_cnv...", flush=True)
    ds_tr = lgb.Dataset(X_tr_cnv, label=y_tr_cnv, free_raw_data=True)
    ds_va = lgb.Dataset(X_val[nv_val], label=y_val_c[nv_val], reference=ds_tr, free_raw_data=True)
    lgb_cnv = lgb.train(
        {**lgb_base, "num_leaves": 31, "min_data_in_leaf": 150},
        ds_tr,
        num_boost_round=700,
        valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(40, verbose=True), lgb.log_evaluation(100)],
    )
    lgb_cnv.save_model(str(DEST / "lgb_cnv.txt"))
    del ds_tr, ds_va
    gc.collect()

    # ---- Family 2: XGBoost Hist Funnel ----
    xgb_base = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": 128,
        "learning_rate": 0.055,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "reg_lambda": 12.0,
        "reg_alpha": 1.0,
        "min_child_weight": 50,
        "n_jobs": 6,
        "random_state": SEED,
        "early_stopping_rounds": 50,
    }
    print("[r5_trio] Training xgb_view...", flush=True)
    xgb_v = xgb.XGBClassifier(n_estimators=1200, max_depth=6, **xgb_base)
    xgb_v.fit(X_tr_v, y_tr_v, eval_set=[(X_val, y_val_v)], verbose=100)
    xgb_v.save_model(str(DEST / "xgb_view.ubj"))

    print("[r5_trio] Training xgb_cv...", flush=True)
    xgb_cv = xgb.XGBClassifier(n_estimators=1000, max_depth=5, **xgb_base)
    xgb_cv.fit(X_tr_cv, y_tr_cv, eval_set=[(X_val[v_val], y_val_c[v_val])], verbose=100)
    xgb_cv.save_model(str(DEST / "xgb_cv.ubj"))

    print("[r5_trio] Training xgb_cnv...", flush=True)
    xgb_cnv = xgb.XGBClassifier(n_estimators=600, max_depth=4, **xgb_base)
    xgb_cnv.fit(X_tr_cnv, y_tr_cnv, eval_set=[(X_val[nv_val], y_val_c[nv_val])], verbose=100)
    xgb_cnv.save_model(str(DEST / "xgb_cnv.ubj"))

    # ---- Family 3: CatBoost Oblivious-Tree Funnel ----
    cb_base = {
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "l2_leaf_reg": 12.0,
        "rsm": 0.65,
        "random_seed": SEED + 7,
        "thread_count": 6,
        "verbose": 100,
    }
    print("[r5_trio] Training cb_view...", flush=True)
    cb_v = CatBoostClassifier(iterations=1200, learning_rate=0.065, depth=6, **cb_base)
    cb_v.fit(Pool(X_tr_v, y_tr_v), eval_set=Pool(X_val, y_val_v), early_stopping_rounds=60)
    cb_v.save_model(str(DEST / "cb_view.cbm"))

    print("[r5_trio] Training cb_cv...", flush=True)
    cb_cv = CatBoostClassifier(iterations=1000, learning_rate=0.055, depth=6, **cb_base)
    cb_cv.fit(Pool(X_tr_cv, y_tr_cv), eval_set=Pool(X_val[v_val], y_val_c[v_val]), early_stopping_rounds=60)
    cb_cv.save_model(str(DEST / "cb_cv.cbm"))

    print("[r5_trio] Training cb_cnv...", flush=True)
    cb_cnv = CatBoostClassifier(iterations=600, learning_rate=0.055, depth=5, **cb_base)
    cb_cnv.fit(Pool(X_tr_cnv, y_tr_cnv), eval_set=Pool(X_val[nv_val], y_val_c[nv_val]), early_stopping_rounds=40)
    cb_cnv.save_model(str(DEST / "cb_cnv.cbm"))

    del X_tr_v, y_tr_v, X_tr_cv, y_tr_cv, X_tr_cnv, y_tr_cnv
    gc.collect()

    def predict_all(X: np.ndarray) -> dict[str, np.ndarray]:
        lpv = adjust_prior(lgb_v.predict(X, num_threads=6), neg_view_factor)
        lpcv = np.clip(lgb_cv.predict(X, num_threads=6).astype(np.float32), 1e-7, 1.0 - 1e-7)
        lpcnv = adjust_prior(lgb_cnv.predict(X, num_threads=6), neg_nv_factor)
        lf = np.clip(lpv * lpcv + (1.0 - lpv) * lpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        xpv = adjust_prior(xgb_v.predict_proba(X)[:, 1], neg_view_factor)
        xpcv = np.clip(xgb_cv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        xpcnv = adjust_prior(xgb_cnv.predict_proba(X)[:, 1], neg_nv_factor)
        xf = np.clip(xpv * xpcv + (1.0 - xpv) * xpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        cpv = adjust_prior(cb_v.predict_proba(X)[:, 1], neg_view_factor)
        cpcv = np.clip(cb_cv.predict_proba(X)[:, 1].astype(np.float32), 1e-7, 1.0 - 1e-7)
        cpcnv = adjust_prior(cb_cnv.predict_proba(X)[:, 1], neg_nv_factor)
        cf = np.clip(cpv * cpcv + (1.0 - cpv) * cpcnv, 1e-7, 1.0 - 1e-7).astype(np.float32)

        trio_log = ((np.log(lf) + np.log(xf) + np.log(cf)) / 3.0).astype(np.float32)
        trio_prob = ((lf + xf + cf) / 3.0).astype(np.float32)
        return {
            "r5_lgb_f": lf,
            "r5_xgb_f": xf,
            "r5_cb_f": cf,
            "r5_trio_log": trio_log,
            "r5_trio_prob": trio_prob,
        }

    # Save val_m5 preds
    vp = predict_all(X_val)
    val_keys.with_columns([pl.Series(k, v) for k, v in vp.items()]).write_parquet(DEST / "val_m5.parquet")
    del X_val, vp
    gc.collect()

    # Strictly out-of-time evaluation on dev2 (-4d)!
    dev2 = pl.read_parquet(POOL_DIR / "dev2.parquet").sort(KEYS)
    d2p = predict_all(dev2.select(feature_cols).to_numpy().astype(np.float32))
    out2 = dev2.select(KEYS).with_columns([pl.Series(k, v) for k, v in d2p.items()])
    out2.write_parquet(DEST / "dev2.parquet")

    # Compare against Submit #3 (r4_funnel_trio_log) and Submit #1/2 on dev2
    r4_gb = pl.read_parquet(ART / "round4/gbdt/dev2.parquet").select(KEYS + ["r4_funnel"])
    r4_fm = pl.read_parquet(ART / "round4/funnels_multi/dev2.parquet").select(
        KEYS + ["r4_xgb_funnel", "r4_cb_funnel"]
    )
    r4_trio = r4_gb.join(r4_fm, on=KEYS).with_columns(
        r4_trio_log=(
            (
                pl.col("r4_funnel").clip(1e-7, 1.0 - 1e-7).log()
                + pl.col("r4_xgb_funnel").clip(1e-7, 1.0 - 1e-7).log()
                + pl.col("r4_cb_funnel").clip(1e-7, 1.0 - 1e-7).log()
            )
            / 3.0
        )
    )
    joined = out2.join(r4_trio.select(KEYS + ["r4_trio_log"]), on=KEYS).with_columns(
        blend_50_50=0.50 * pl.col("r5_trio_log") + 0.50 * pl.col("r4_trio_log"),
        blend_70_30=0.70 * pl.col("r5_trio_log") + 0.30 * pl.col("r4_trio_log"),
    )

    base_sr = (
        pl.read_parquet(ART / "ltr_preds/setrank_v2/dev2.parquet", columns=KEYS + ["score"])
        .join(out2.select(Q).unique(), on=Q, how="semi")
        .rename({"score": "setrank_v2"})
    )
    ref_sr = evaluate(base_sr, "dev2", "setrank_v2")
    ref_r4 = evaluate(joined, "dev2", "r4_trio_log")
    targets = pl.read_parquet(CACHE / "dev2/targets.parquet").select(KEYS).unique()
    joined = joined.join(base_sr.select(KEYS).with_columns(in_base=pl.lit(True)), on=KEYS, how="left")

    res = {}
    for m in [
        "r4_trio_log",
        "r5_lgb_f",
        "r5_xgb_f",
        "r5_cb_f",
        "r5_trio_log",
        "r5_trio_prob",
        "blend_70_30",
        "blend_50_50",
    ]:
        perf = evaluate(joined, "dev2", m)
        top10 = joined.sort([Q, m, I], descending=[False, True, False]).group_by(Q).head(10)
        hits = top10.join(targets, on=KEYS, how="semi")
        d_sr = (perf["ndcg"] - ref_sr["ndcg"]).to_numpy()
        d_r4 = (perf["ndcg"] - ref_r4["ndcg"]).to_numpy()
        res[m] = {
            "ndcg": float(perf["ndcg"].mean()),
            "r100": float(perf["r100"].mean()),
            "hits10": len(hits),
            "extra_hits10": int(hits["in_base"].null_count()),
            "extra_slots10": int(top10["in_base"].null_count()),
            "delta_vs_sr": float(d_sr.mean()),
            "delta_vs_r4": float(d_r4.mean()),
            "ci_vs_r4": interval(d_r4, perf["user_id"].to_numpy()),
        }
        print(
            f"dev2 {m:14s} ndcg={res[m]['ndcg']:.5f} r100={res[m]['r100']:.5f} "
            f"hits10={res[m]['hits10']} (ex={res[m]['extra_hits10']}/{res[m]['extra_slots10']}) "
            f"d_sr={res[m]['delta_vs_sr']:+.5f} d_r4={res[m]['delta_vs_r4']:+.5f}",
            flush=True,
        )

    report = {
        "train_slices": TRAIN_SLICES,
        "val_slice": VAL_SLICE,
        "neg_view_factor": neg_view_factor,
        "neg_nv_factor": neg_nv_factor,
        "dev2": res,
        "seconds": time.perf_counter() - t0,
    }
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"[r5_trio] Done in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
