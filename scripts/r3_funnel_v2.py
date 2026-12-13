"""Train Funnel (P(view), P(contact|view)) and View-Graded ExtraTrees on full 176-feature LTR v2."""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "6"
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import polars as pl
from growth_compare import evaluate, interval

from recsys.data import CACHE, DAY, ROOT, TIME, raw
from recsys.ltr.train_gbdt import _clip_age_features, _compute_groups

ART = ROOT / "artifacts"
LTR_V2 = ART / "ltr_cache_v2"
DEST = ART / "round3/funnel_v2"
TRAIN_SLICES = ["train_m14", "train_m13", "train_m12", "train_m11", "train_m10"]
VAL_SLICE = "val_m9"
DEV_SLICES = ["dev1", "dev2"]
KEYS = ["request_id", "item_id"]
SEED = 2027
NEG_MOD = 10


def split_dir(name: str) -> Path:
    return (CACHE if name.startswith("dev") else ART / "train_splits") / name


def future_view_pairs(name: str, req: pl.DataFrame) -> pl.DataFrame:
    """Pairs (user_id, item_id) with a view event strictly in (cutoff, cutoff + 24h]."""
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
        if "label" not in df.columns:
            tgt = (
                pl.read_parquet(d / "targets.parquet")
                .select(KEYS)
                .unique()
                .with_columns(pl.lit(1, dtype=pl.UInt8).alias("label"))
            )
            df = df.join(tgt, on=KEYS, how="left").with_columns(
                pl.col("label").fill_null(0).cast(pl.UInt8)
            )
    return df, feature_cols


def adjust_prior(prob: np.ndarray, neg_factor: float) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p)) - math.log(neg_factor)
    return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    print("[r3_funnel_v2] Loading val_m9...", flush=True)
    val_df, feature_cols = load_v2_slice(VAL_SLICE, positive_requests_only=False, with_view_label=True)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val_contact = val_df["label"].to_numpy().astype(np.int32)
    y_val_view = val_df["viewed"].to_numpy().astype(np.int32)
    req_val = val_df["request_id"].to_numpy()
    grp_val = _compute_groups(req_val)
    val_keys = val_df.select(KEYS)
    del val_df
    gc.collect()

    print(
        f"[r3_funnel_v2] val_m9 rows={len(y_val_contact)} contacts={y_val_contact.sum()} "
        f"views={y_val_view.sum()} features={len(feature_cols)}",
        flush=True,
    )

    print("[r3_funnel_v2] Loading 5 train slices...", flush=True)
    tr_dfs = []
    for s in TRAIN_SLICES:
        sdf, fcols = load_v2_slice(s, positive_requests_only=False, with_view_label=True)
        assert fcols == feature_cols
        sdf = sdf.with_columns((pl.lit(f"{s}:") + pl.col("request_id")).alias("request_id"))
        tr_dfs.append(sdf)
    train_df = pl.concat(tr_dfs).sort(["request_id", "item_id"], maintain_order=True)
    del tr_dfs
    gc.collect()

    X_tr = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr_contact = train_df["label"].to_numpy().astype(np.int32)
    y_tr_view = train_df["viewed"].to_numpy().astype(np.int32)
    req_tr = train_df["request_id"].to_numpy()
    grp_tr = _compute_groups(req_tr)
    tr_hash_keep = (
        train_df.select((pl.struct(KEYS).hash(seed=SEED) % NEG_MOD == 0).alias("k"))["k"].to_numpy()
    )
    del train_df
    gc.collect()

    print(
        f"[r3_funnel_v2] train rows={len(y_tr_contact)} contacts={y_tr_contact.sum()} "
        f"views={y_tr_view.sum()} groups={len(grp_tr)} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    base_et = {
        "extra_trees": True,
        "learning_rate": 0.06,
        "num_leaves": 63,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.8,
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

    # 1. ExtraTrees LambdaRank v2 (direct contact baseline on 176 features, 5 days)
    print("[r3_funnel_v2] Training extratrees_v2 (LambdaRank contact)...", flush=True)
    ds_tr_c = lgb.Dataset(X_tr, label=y_tr_contact, group=grp_tr, free_raw_data=False)
    ds_val_c = lgb.Dataset(X_val, label=y_val_contact, group=grp_val, reference=ds_tr_c, free_raw_data=False)
    b_et = lgb.train(
        {**base_et, "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10]},
        ds_tr_c,
        num_boost_round=1200,
        valid_sets=[ds_val_c],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_et.save_model(str(DEST / "extratrees_v2.txt"))
    boosters["extratrees_v2"] = b_et
    del ds_tr_c
    gc.collect()

    # 2. View-Graded Multi-Task ExtraTrees LambdaRank v2 (contact=2, view=1, none=0)
    print("[r3_funnel_v2] Training multitask_et_v2 (graded contact=2, view=1)...", flush=True)
    y_tr_graded = np.where(y_tr_contact == 1, 2, np.where(y_tr_view == 1, 1, 0)).astype(np.int32)
    ds_tr_g = lgb.Dataset(X_tr, label=y_tr_graded, group=grp_tr, free_raw_data=True)
    b_mt = lgb.train(
        {
            **base_et,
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
    b_mt.save_model(str(DEST / "multitask_et_v2.txt"))
    boosters["multitask_et_v2"] = b_mt
    del ds_tr_g, ds_val_c, y_tr_graded
    gc.collect()

    # 3. Funnel Stage 1: P(view) (all views/contacts + 10% non-views, with exact prior correction)
    print("[r3_funnel_v2] Training view_v2 (P(view))...", flush=True)
    view_keep = (y_tr_view == 1) | (y_tr_contact == 1) | tr_hash_keep
    neg_view_factor = float(
        ((y_tr_view == 0) & (y_tr_contact == 0)).sum()
        / max(((y_tr_view == 0) & (y_tr_contact == 0) & tr_hash_keep).sum(), 1)
    )
    ds_tr_v = lgb.Dataset(X_tr[view_keep], label=y_tr_view[view_keep], free_raw_data=True)
    ds_val_v = lgb.Dataset(X_val, label=y_val_view, reference=ds_tr_v, free_raw_data=True)
    b_view = lgb.train(
        {**base_et, "objective": "binary", "metric": "binary_logloss", "min_data_in_leaf": 120},
        ds_tr_v,
        num_boost_round=1200,
        valid_sets=[ds_val_v],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_view.save_model(str(DEST / "view_v2.txt"))
    boosters["view_v2"] = b_view
    del ds_tr_v, ds_val_v, view_keep
    gc.collect()

    # 4. Funnel Stage 2a: P(contact | view) trained ONLY on viewed==1
    print("[r3_funnel_v2] Training contact_given_view_v2...", flush=True)
    v_tr = y_tr_view == 1
    v_val = y_val_view == 1
    ds_tr_cv = lgb.Dataset(X_tr[v_tr], label=y_tr_contact[v_tr], free_raw_data=True)
    ds_val_cv = lgb.Dataset(X_val[v_val], label=y_val_contact[v_val], reference=ds_tr_cv, free_raw_data=True)
    b_cv = lgb.train(
        {**base_et, "objective": "binary", "metric": "binary_logloss", "num_leaves": 47},
        ds_tr_cv,
        num_boost_round=1000,
        valid_sets=[ds_val_cv],
        callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)],
    )
    b_cv.save_model(str(DEST / "contact_given_view_v2.txt"))
    boosters["contact_given_view_v2"] = b_cv
    del ds_tr_cv, ds_val_cv, v_tr, v_val
    gc.collect()

    # 5. Funnel Stage 2b: P(contact | ~view) trained on viewed==0 with 10% neg sampling
    print("[r3_funnel_v2] Training contact_given_noview_v2...", flush=True)
    nv_tr_all = y_tr_view == 0
    nv_tr = nv_tr_all & ((y_tr_contact == 1) | tr_hash_keep)
    neg_nv_factor = float(
        (nv_tr_all & (y_tr_contact == 0)).sum()
        / max((nv_tr_all & (y_tr_contact == 0) & tr_hash_keep).sum(), 1)
    )
    nv_val = y_val_view == 0
    ds_tr_cnv = lgb.Dataset(X_tr[nv_tr], label=y_tr_contact[nv_tr], free_raw_data=True)
    ds_val_cnv = lgb.Dataset(X_val[nv_val], label=y_val_contact[nv_val], reference=ds_tr_cnv, free_raw_data=True)
    b_cnv = lgb.train(
        {**base_et, "objective": "binary", "metric": "binary_logloss", "num_leaves": 31, "min_data_in_leaf": 150},
        ds_tr_cnv,
        num_boost_round=800,
        valid_sets=[ds_val_cnv],
        callbacks=[lgb.early_stopping(40, verbose=True), lgb.log_evaluation(50)],
    )
    b_cnv.save_model(str(DEST / "contact_given_noview_v2.txt"))
    boosters["contact_given_noview_v2"] = b_cnv
    del ds_tr_cnv, ds_val_cnv, nv_tr_all, nv_tr, nv_val, X_tr, y_tr_contact, y_tr_view, grp_tr, tr_hash_keep
    gc.collect()

    def predict_all(X: np.ndarray) -> dict[str, np.ndarray]:
        p_view = adjust_prior(boosters["view_v2"].predict(X), neg_view_factor)
        p_cv = np.clip(boosters["contact_given_view_v2"].predict(X).astype(np.float32), 1e-7, 1.0 - 1e-7)
        p_cnv = adjust_prior(boosters["contact_given_noview_v2"].predict(X), neg_nv_factor)
        via_view = (p_view * p_cv).astype(np.float32)
        funnel = (via_view + (1.0 - p_view) * p_cnv).astype(np.float32)
        return {
            "extratrees_v2": boosters["extratrees_v2"].predict(X).astype(np.float32),
            "multitask_et_v2": boosters["multitask_et_v2"].predict(X).astype(np.float32),
            "view_v2": p_view,
            "contact_given_view_v2": p_cv,
            "via_view_v2": via_view,
            "funnel_v2": funnel,
        }

    # Save val_m9 predictions
    val_preds = predict_all(X_val)
    val_out = val_keys.with_columns([pl.Series(k, v) for k, v in val_preds.items()])
    val_out.write_parquet(DEST / "val_m9.parquet")
    del X_val, val_out, val_preds
    gc.collect()

    # Score and evaluate on dev1 and dev2 (positive requests, exact same protocol as round2)
    report: dict[str, dict] = {
        "neg_view_factor": neg_view_factor,
        "neg_nv_factor": neg_nv_factor,
        "seconds": 0.0,
    }
    for s in DEV_SLICES:
        sdf, _ = load_v2_slice(s, positive_requests_only=True, with_view_label=False)
        X_s = sdf.select(feature_cols).to_numpy().astype(np.float32)
        preds = predict_all(X_s)
        out = sdf.select(KEYS).with_columns([pl.Series(k, v) for k, v in preds.items()])
        out.write_parquet(DEST / f"{s}.parquet")

        base_sr = (
            pl.read_parquet(ART / f"ltr_preds/setrank_v2/{s}.parquet", columns=KEYS + ["score"])
            .join(out.select("request_id").unique(), on="request_id", how="semi")
            .rename({"score": "setrank_v2"})
        )
        base_et_v1 = (
            pl.read_parquet(ART / f"ltr_preds/lgbm_extratrees/{s}.parquet", columns=KEYS + ["score"])
            .join(out.select("request_id").unique(), on="request_id", how="semi")
            .rename({"score": "lgbm_extratrees"})
        )
        joined = out.join(base_sr, on=KEYS, how="inner").join(base_et_v1, on=KEYS, how="inner")

        # Per-request z-score blends (fixed weights, zero dev tuning)
        def z(col: str) -> pl.Expr:
            return (pl.col(col) - pl.col(col).mean().over("request_id")) / (
                pl.col(col).std(ddof=0).over("request_id") + 1e-6
            )

        joined = joined.with_columns(
            mix_baseline=0.35 * z("setrank_v2") + 0.65 * z("lgbm_extratrees"),
            sr_plus_et_v2=0.35 * z("setrank_v2") + 0.65 * z("extratrees_v2"),
            sr_plus_mt_v2=0.35 * z("setrank_v2") + 0.65 * z("multitask_et_v2"),
            sr_plus_funnel_v2=0.50 * z("setrank_v2") + 0.50 * z("funnel_v2"),
            mix_plus_mt_funnel=(
                0.30 * z("setrank_v2")
                + 0.25 * z("lgbm_extratrees")
                + 0.25 * z("multitask_et_v2")
                + 0.20 * z("funnel_v2")
            ),
        )

        ref = evaluate(joined, s, "setrank_v2")
        mix_ref = evaluate(joined, s, "mix_baseline")
        res = {}
        for col in [
            "setrank_v2",
            "mix_baseline",
            "extratrees_v2",
            "multitask_et_v2",
            "view_v2",
            "via_view_v2",
            "funnel_v2",
            "sr_plus_et_v2",
            "sr_plus_mt_v2",
            "sr_plus_funnel_v2",
            "mix_plus_mt_funnel",
        ]:
            perf = evaluate(joined, s, col)
            d_sr = (perf["ndcg"] - ref["ndcg"]).to_numpy()
            d_mix = (perf["ndcg"] - mix_ref["ndcg"]).to_numpy()
            res[col] = {
                "ndcg": float(perf["ndcg"].mean()),
                "r100": float(perf["r100"].mean()),
                "hits10": int(perf["hits"].sum()),
                "delta_vs_sr": float(d_sr.mean()),
                "ci_vs_sr": interval(d_sr, perf["user_id"].to_numpy()),
                "delta_vs_mix": float(d_mix.mean()),
                "ci_vs_mix": interval(d_mix, perf["user_id"].to_numpy()),
            }
            print(
                f"{s} {col:20s} ndcg={res[col]['ndcg']:.5f} r100={res[col]['r100']:.5f} "
                f"hits10={res[col]['hits10']} d_mix={res[col]['delta_vs_mix']:+.5f}",
                flush=True,
            )
        report[s] = res

    report["seconds"] = time.perf_counter() - t0
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"[r3_funnel_v2] Done in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
