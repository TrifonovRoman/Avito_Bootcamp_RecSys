"""Train diverse GBDT rankers & Funnel on the full 130-feature expanded LTR pool."""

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
from growth_compare import evaluate, interval

from recsys.data import CACHE, ROOT
from recsys.ltr.train_gbdt import _compute_groups

ART = ROOT / "artifacts"
POOL_DIR = ART / "round4/pool_cache"
DEST = ART / "round4/gbdt"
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

    print("[r4_gbdt] Loading val_m9 expanded pool...", flush=True)
    val_df = pl.read_parquet(POOL_DIR / f"{VAL_SLICE}.parquet").sort(KEYS)
    feature_cols = [c for c in val_df.columns if c not in (Q, I, "label", "viewed")]
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val_c = val_df["label"].to_numpy().astype(np.int32)
    y_val_v = val_df["viewed"].to_numpy().astype(np.int32)
    grp_val = _compute_groups(val_df[Q].to_numpy())
    val_keys = val_df.select(KEYS)
    del val_df
    gc.collect()
    print(
        f"[r4_gbdt] val_m9 rows={len(y_val_c)} contacts={y_val_c.sum()} "
        f"views={y_val_v.sum()} features={len(feature_cols)}",
        flush=True,
    )

    print("[r4_gbdt] Loading 4 train expanded pools (m13..m10)...", flush=True)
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

    X_tr = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr_c = train_df["label"].to_numpy().astype(np.int32)
    y_tr_v = train_df["viewed"].to_numpy().astype(np.int32)
    grp_tr = _compute_groups(train_df[Q].to_numpy())
    tr_hash_keep = (
        train_df.select((pl.struct(KEYS).hash(seed=SEED) % NEG_MOD == 0).alias("k"))["k"].to_numpy()
    )
    del train_df
    gc.collect()
    print(
        f"[r4_gbdt] train rows={len(y_tr_c)} contacts={y_tr_c.sum()} "
        f"views={y_tr_v.sum()} groups={len(grp_tr)} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    base_et = {
        "extra_trees": True,
        "learning_rate": 0.055,
        "num_leaves": 63,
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

    boosters: dict[str, lgb.Booster] = {}

    # 1. Expanded ExtraTrees LambdaRank (contact)
    print("[r4_gbdt] Training r4_extratrees...", flush=True)
    ds_tr_c = lgb.Dataset(X_tr, label=y_tr_c, group=grp_tr, feature_name=feature_cols, free_raw_data=False)
    ds_val_c = lgb.Dataset(X_val, label=y_val_c, group=grp_val, reference=ds_tr_c, free_raw_data=False)
    b_et = lgb.train(
        {**base_et, "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10]},
        ds_tr_c,
        num_boost_round=1200,
        valid_sets=[ds_val_c],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_et.save_model(str(DEST / "r4_extratrees.txt"))
    boosters["r4_extratrees"] = b_et
    imps = sorted(
        zip(feature_cols, b_et.feature_importance(importance_type="gain").tolist()),
        key=lambda x: -x[1],
    )
    (DEST / "feature_importance_et.json").write_text(json.dumps(imps[:40], indent=2))

    # 2. Expanded Standard LambdaRank (non-extratrees for tree diversity)
    print("[r4_gbdt] Training r4_lambdarank...", flush=True)
    b_lr = lgb.train(
        {
            **base_et,
            "extra_trees": False,
            "num_leaves": 47,
            "learning_rate": 0.05,
            "seed": SEED + 7,
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
        },
        ds_tr_c,
        num_boost_round=1200,
        valid_sets=[ds_val_c],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_lr.save_model(str(DEST / "r4_lambdarank.txt"))
    boosters["r4_lambdarank"] = b_lr
    del ds_tr_c
    gc.collect()

    # 3. Expanded View-Graded Multi-Task ExtraTrees (contact=2, view=1, none=0)
    print("[r4_gbdt] Training r4_multitask_et...", flush=True)
    y_tr_g = np.where(y_tr_c == 1, 2, np.where(y_tr_v == 1, 1, 0)).astype(np.int32)
    ds_tr_g = lgb.Dataset(X_tr, label=y_tr_g, group=grp_tr, feature_name=feature_cols, free_raw_data=True)
    b_mt = lgb.train(
        {
            **base_et,
            "seed": SEED + 13,
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "label_gain": [0.0, 1.0, 6.0],
        },
        ds_tr_g,
        num_boost_round=1200,
        valid_sets=[ds_val_c],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_mt.save_model(str(DEST / "r4_multitask_et.txt"))
    boosters["r4_multitask_et"] = b_mt
    del ds_tr_g, ds_val_c, y_tr_g
    gc.collect()

    # 4. Expanded Funnel: P(view), P(contact|view), P(contact|~view)
    print("[r4_gbdt] Training r4_view...", flush=True)
    view_keep = (y_tr_v == 1) | (y_tr_c == 1) | tr_hash_keep
    neg_view_factor = float(
        ((y_tr_v == 0) & (y_tr_c == 0)).sum()
        / max(((y_tr_v == 0) & (y_tr_c == 0) & tr_hash_keep).sum(), 1)
    )
    ds_tr_v = lgb.Dataset(X_tr[view_keep], label=y_tr_v[view_keep], free_raw_data=True)
    ds_val_v = lgb.Dataset(X_val, label=y_val_v, reference=ds_tr_v, free_raw_data=True)
    b_view = lgb.train(
        {**base_et, "objective": "binary", "metric": "binary_logloss", "num_leaves": 63},
        ds_tr_v,
        num_boost_round=1200,
        valid_sets=[ds_val_v],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_view.save_model(str(DEST / "r4_view.txt"))
    boosters["r4_view"] = b_view
    del ds_tr_v, ds_val_v, view_keep
    gc.collect()

    print("[r4_gbdt] Training r4_contact_given_view...", flush=True)
    v_tr = y_tr_v == 1
    v_val = y_val_v == 1
    ds_tr_cv = lgb.Dataset(X_tr[v_tr], label=y_tr_c[v_tr], free_raw_data=True)
    ds_val_cv = lgb.Dataset(X_val[v_val], label=y_val_c[v_val], reference=ds_tr_cv, free_raw_data=True)
    b_cv = lgb.train(
        {**base_et, "objective": "binary", "metric": "binary_logloss", "num_leaves": 47},
        ds_tr_cv,
        num_boost_round=1000,
        valid_sets=[ds_val_cv],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_cv.save_model(str(DEST / "r4_contact_given_view.txt"))
    boosters["r4_contact_given_view"] = b_cv
    del ds_tr_cv, ds_val_cv, v_tr, v_val
    gc.collect()

    print("[r4_gbdt] Training r4_contact_given_noview...", flush=True)
    nv_all = y_tr_v == 0
    nv_tr = nv_all & ((y_tr_c == 1) | tr_hash_keep)
    neg_nv_factor = float(
        (nv_all & (y_tr_c == 0)).sum()
        / max((nv_all & (y_tr_c == 0) & tr_hash_keep).sum(), 1)
    )
    nv_val = y_val_v == 0
    ds_tr_cnv = lgb.Dataset(X_tr[nv_tr], label=y_tr_c[nv_tr], free_raw_data=True)
    ds_val_cnv = lgb.Dataset(X_val[nv_val], label=y_val_c[nv_val], reference=ds_tr_cnv, free_raw_data=True)
    b_cnv = lgb.train(
        {**base_et, "objective": "binary", "metric": "binary_logloss", "num_leaves": 31, "min_data_in_leaf": 150},
        ds_tr_cnv,
        num_boost_round=800,
        valid_sets=[ds_val_cnv],
        callbacks=[lgb.early_stopping(40, verbose=True), lgb.log_evaluation(50)],
    )
    b_cnv.save_model(str(DEST / "r4_contact_given_noview.txt"))
    boosters["r4_contact_given_noview"] = b_cnv
    del ds_tr_cnv, ds_val_cnv, nv_all, nv_tr, nv_val, X_tr, y_tr_c, y_tr_v, grp_tr, tr_hash_keep
    gc.collect()

    def predict_all(X: np.ndarray) -> dict[str, np.ndarray]:
        p_view = adjust_prior(boosters["r4_view"].predict(X), neg_view_factor)
        p_cv = np.clip(boosters["r4_contact_given_view"].predict(X).astype(np.float32), 1e-7, 1.0 - 1e-7)
        p_cnv = adjust_prior(boosters["r4_contact_given_noview"].predict(X), neg_nv_factor)
        via_view = (p_view * p_cv).astype(np.float32)
        funnel = (via_view + (1.0 - p_view) * p_cnv).astype(np.float32)
        return {
            "r4_extratrees": boosters["r4_extratrees"].predict(X).astype(np.float32),
            "r4_lambdarank": boosters["r4_lambdarank"].predict(X).astype(np.float32),
            "r4_multitask_et": boosters["r4_multitask_et"].predict(X).astype(np.float32),
            "r4_view": p_view,
            "r4_via_view": via_view,
            "r4_funnel": funnel,
        }

    # Save val_m9 predictions
    val_preds = predict_all(X_val)
    val_keys.with_columns([pl.Series(k, v) for k, v in val_preds.items()]).write_parquet(
        DEST / "val_m9.parquet"
    )
    del X_val, val_preds
    gc.collect()

    # Evaluate on dev1 & dev2
    report: dict[str, object] = {
        "features": len(feature_cols),
        "neg_view_factor": neg_view_factor,
        "neg_nv_factor": neg_nv_factor,
    }
    for s in DEV_SLICES:
        sdf = pl.read_parquet(POOL_DIR / f"{s}.parquet").sort(KEYS)
        X_s = sdf.select(feature_cols).to_numpy().astype(np.float32)
        preds = predict_all(X_s)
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
        et_path = ART / f"ltr_preds/lgbm_extratrees/{s}.parquet"
        has_refs = sr_path.exists() and et_path.exists()
        ref_sr = ref_mix = None
        if has_refs:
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
        out_eval = out_eval.with_columns(
            log_funnel=pl.col("r4_funnel").clip(1e-7, 1.0 - 1e-7).log(),
        )

        def z(col: str) -> pl.Expr:
            return (pl.col(col) - pl.col(col).mean().over(Q)) / (
                pl.col(col).std(ddof=0).over(Q) + 1e-6
            )

        out_eval = out_eval.with_columns(
            r4_gbdt_blend=(
                0.35 * z("r4_extratrees")
                + 0.25 * z("r4_lambdarank")
                + 0.25 * z("r4_multitask_et")
                + 0.15 * z("log_funnel")
            )
        )

        res = {}
        for m in [
            "r4_extratrees",
            "r4_lambdarank",
            "r4_multitask_et",
            "r4_view",
            "r4_funnel",
            "r4_gbdt_blend",
        ]:
            perf = evaluate(out_eval, s, m)
            top10 = (
                out_eval.sort([Q, m, I], descending=[False, True, False])
                .group_by(Q)
                .head(10)
            )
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
            res[m] = entry
            print(
                f"{s} {m:16s} ndcg={res[m]['ndcg']:.5f} r100={res[m]['r100']:.5f} "
                f"hits10={res[m]['hits10']} (extra={res[m]['extra_hits10']}/{res[m]['extra_slots10']})",
                flush=True,
            )
        report[s] = res

    report["seconds"] = time.perf_counter() - t0
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"[r4_gbdt] Done in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
