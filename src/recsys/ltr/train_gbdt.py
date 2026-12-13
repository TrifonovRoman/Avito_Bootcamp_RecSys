"""Train and evaluate LightGBM, CatBoost, XGBoost LTR models and their ensemble."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from ..data import CFG, ROOT
from ..retrieval import build_or_load_item_stats, retrieve_fresh_pop

LTR_CACHE = ROOT / "artifacts/ltr_cache"
MODELS_DIR = ROOT / "artifacts/models"
PREDS_DIR = ROOT / "artifacts/ltr_preds"

TRAIN_SLICES = ["train_m14", "train_m12", "train_m10"]
VAL_SLICE = "val_m9"


def _clip_age_features(df: pl.DataFrame) -> pl.DataFrame:
    """Clip unbounded history age features to the 14d (336h) lookback window to prevent temporal shift."""
    exprs = []
    if "age_hours" in df.columns:
        exprs.append(pl.col("age_hours").clip(upper_bound=336.0))
    if "active_span_h" in df.columns:
        exprs.append(pl.col("active_span_h").clip(upper_bound=336.0))
    if "cand_vs_anc_age_h" in df.columns:
        exprs.append(pl.col("cand_vs_anc_age_h").clip(lower_bound=-336.0, upper_bound=336.0))
    if exprs:
        df = df.with_columns(exprs)
    if "age_hours" in df.columns:
        re_exprs = []
        if "age_hours_req_rmax" in df.columns:
            re_exprs.append(
                (pl.col("age_hours") / (pl.col("age_hours").max().over("request_id") + 1e-5))
                .cast(pl.Float32)
                .alias("age_hours_req_rmax")
            )
        if "age_hours_req_z" in df.columns:
            re_exprs.append(
                (
                    (pl.col("age_hours") - pl.col("age_hours").mean().over("request_id"))
                    / (pl.col("age_hours").std().over("request_id").fill_null(0.0) + 1e-5)
                )
                .cast(pl.Float32)
                .alias("age_hours_req_z")
            )
        if re_exprs:
            df = df.with_columns(re_exprs)
    return df


def _load_slice(
    name: str,
    feature_cols: list[str] | None = None,
    cache_dir: Path | None = None,
    clip_age_14d: bool = False,
) -> tuple[pl.DataFrame, list[str]]:
    base_dir = cache_dir or LTR_CACHE
    df = pl.read_parquet(base_dir / f"{name}.parquet")
    df = df.sort("request_id", maintain_order=True)
    if clip_age_14d:
        df = _clip_age_features(df)
    if feature_cols is None:
        feature_cols = [
            c for c in df.columns if c not in ("request_id", "item_id", "label")
        ]
    return df, feature_cols


def _compute_groups(req_ids: np.ndarray) -> np.ndarray:
    """Return group sizes for contiguous sorted request_id array."""
    _, idx, counts = np.unique(req_ids, return_index=True, return_counts=True)
    order = np.argsort(idx)
    return counts[order].astype(np.int32)


def _eval_ndcg10_df(df_keys: pl.DataFrame, scores: np.ndarray, split_dir: Path | None = None) -> float:
    """Fast NDCG@10 on a labeled candidate DataFrame (request_id, item_id, label)."""
    tmp = df_keys.with_columns(pl.Series("_sc", scores, dtype=pl.Float32))
    ranked = (
        tmp.sort(["request_id", "_sc", "item_id"], descending=[False, True, False])
        .group_by("request_id", maintain_order=True)
        .head(10)
    )
    gains = [1.0 / math.log2(i + 2) for i in range(10)]
    if split_dir is not None and (split_dir / "targets.parquet").exists():
        labels: dict[str, set[int]] = defaultdict(set)
        for q, it in pl.read_parquet(split_dir / "targets.parquet").iter_rows():
            labels[q].add(it)
    else:
        labels = defaultdict(set)
        for q, it in df_keys.filter(pl.col("label") == 1).select("request_id", "item_id").iter_rows():
            labels[q].add(it)

    ndcg = 0.0
    n_pos = len(labels)
    if n_pos == 0:
        return 0.0
    for q, items in ranked.group_by("request_id", maintain_order=True).agg(pl.col("item_id")).iter_rows():
        rel = labels.get(q)
        if not rel:
            continue
        dcg = sum(g for g, it in zip(gains, items) if it in rel)
        ndcg += dcg / sum(gains[: len(rel)])
    return ndcg / n_pos


def _zscore_per_request(df_keys: pl.DataFrame, scores: np.ndarray) -> np.ndarray:
    s = (
        df_keys.select("request_id")
        .with_columns(pl.Series("_sc", scores.astype(np.float64)))
        .with_columns(
            z=(
                (pl.col("_sc") - pl.col("_sc").mean().over("request_id"))
                / (pl.col("_sc").std().over("request_id").fill_null(0.0) + 1e-6)
            ).cast(pl.Float32)
        )
    )
    return s["z"].to_numpy()


def _save_cand_preds(model_name: str, split_name: str, df_keys: pl.DataFrame, scores: np.ndarray) -> Path:
    out_dir = PREDS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split_name}.parquet"
    df_keys.select("request_id", "item_id").with_columns(
        pl.Series("score", scores.astype(np.float32))
    ).write_parquet(out_path)
    return out_path


def train_and_predict_model(model_name: str, config: dict) -> None:
    """Train a GBDT ranker on train_m14+train_m12+train_m10 (early-stop val_m9) if not cached,
    then score val_m9, dev1, and dev2 candidate tables.
    """
    t0 = time.perf_counter()
    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    meta_path = model_dir / "meta.json"

    cache_dir = Path(config["ltr_cache_dir"]) if config.get("ltr_cache_dir") else LTR_CACHE
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    train_slices = list(config.get("train_slices", TRAIN_SLICES))
    val_slice = config.get("val_slice", VAL_SLICE)
    clip_age_14d = bool(config.get("clip_age_14d", False))

    val_df, feature_cols = _load_slice(val_slice, cache_dir=cache_dir, clip_age_14d=clip_age_14d)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val = val_df["label"].to_numpy().astype(np.int32)
    req_val = val_df["request_id"].to_numpy()
    grp_val = _compute_groups(req_val)

    need_train = not meta_path.exists() or bool(config.get("force_retrain", False))
    if need_train:
        train_dfs = []
        for sname in train_slices:
            sdf, _ = _load_slice(sname, feature_cols, cache_dir=cache_dir, clip_age_14d=clip_age_14d)
            # Make request_ids unique across slices in case same user_anchor appears on two days
            sdf = sdf.with_columns((pl.lit(f"{sname}:") + pl.col("request_id")).alias("request_id"))
            train_dfs.append(sdf)
        train_df = pl.concat(train_dfs).sort("request_id", maintain_order=True)
        del train_dfs
        gc.collect()

        max_neg = config.get("train_max_neg_per_query")
        if max_neg is not None:
            max_neg = int(max_neg)
            # Keep only queries that have >= 1 positive target, keep all positives + top hard negs + random negs
            pos_reqs = train_df.filter(pl.col("label") == 1).select("request_id").unique()
            train_df = train_df.join(pos_reqs, on="request_id", how="semi")
            pos_df = train_df.filter(pl.col("label") == 1)
            n_hard = max(1, int(max_neg * 0.625))
            n_rand = max(0, max_neg - n_hard)
            neg_df = train_df.filter(pl.col("label") == 0)
            hard_neg = (
                neg_df.sort(["request_id", "rrf_sc", "item_id"], descending=[False, True, False])
                .group_by("request_id", maintain_order=True)
                .head(n_hard)
            )
            if n_rand > 0:
                rand_neg = (
                    neg_df.join(hard_neg.select("request_id", "item_id"), on=["request_id", "item_id"], how="anti")
                    .with_columns(pl.col("item_id").hash(seed=2027).alias("_h"))
                    .sort(["request_id", "_h"])
                    .group_by("request_id", maintain_order=True)
                    .head(n_rand)
                    .drop("_h")
                )
                train_df = pl.concat([pos_df, hard_neg, rand_neg]).sort("request_id", maintain_order=True)
            else:
                train_df = pl.concat([pos_df, hard_neg]).sort("request_id", maintain_order=True)
            del pos_reqs, pos_df, neg_df, hard_neg
            gc.collect()

        X_tr = train_df.select(feature_cols).to_numpy().astype(np.float32)
        y_tr = train_df["label"].to_numpy().astype(np.int32)
        req_tr = train_df["request_id"].to_numpy()
        grp_tr = _compute_groups(req_tr)
        del train_df
        gc.collect()
        print(
            f"[{model_name}] train rows={len(y_tr)} pos={y_tr.sum()} groups={len(grp_tr)} | "
            f"val rows={len(y_val)} pos={y_val.sum()} groups={len(grp_val)}",
            flush=True,
        )
    else:
        X_tr = y_tr = req_tr = grp_tr = None

    family = config["family"]
    params = dict(config.get("params", {}))
    seeds = config.get("seeds")
    val_split_dir = ROOT / "artifacts/train_splits" / val_slice

    if family in ("lgbm_rank", "lgbm_xendcg"):
        import lightgbm as lgb
        seed_list = [int(s) for s in seeds] if seeds else [int(params.get("random_state", 2027))]
        boosters = []
        for s_idx, seed_val in enumerate(seed_list):
            model_file = model_dir / (f"model_s{seed_val}.txt" if len(seed_list) > 1 else "model.txt")
            if need_train:
                p_cur = dict(params, random_state=seed_val)
                ranker = lgb.LGBMRanker(**p_cur)
                ranker.fit(
                    X_tr,
                    y_tr,
                    group=grp_tr,
                    eval_set=[(X_val, y_val)],
                    eval_group=[grp_val],
                    eval_at=[10],
                    callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=(s_idx == 0)), lgb.log_evaluation(100)],
                )
                ranker.booster_.save_model(str(model_file))
                if s_idx == 0:
                    imps = sorted(
                        zip(feature_cols, ranker.booster_.feature_importance(importance_type="gain").tolist()),
                        key=lambda x: -x[1],
                    )
                    (model_dir / "feature_importance.json").write_text(json.dumps(imps[:40], indent=2))
                boosters.append(ranker.booster_)
            else:
                boosters.append(lgb.Booster(model_file=str(model_file)))
        predict_fn = lambda X: np.mean([b.predict(X) for b in boosters], axis=0)

    elif family == "lgbm_binary":
        import lightgbm as lgb
        model_file = model_dir / "model.txt"
        if need_train:
            clf = lgb.LGBMClassifier(**params)
            clf.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=True), lgb.log_evaluation(100)],
            )
            clf.booster_.save_model(str(model_file))
            booster = clf.booster_
        else:
            booster = lgb.Booster(model_file=str(model_file))
        predict_fn = lambda X: booster.predict(X)

    elif family == "catboost_rank":
        from catboost import CatBoostRanker, Pool
        model_file = model_dir / "model.cbm"
        if need_train:
            tr_pool = Pool(data=X_tr, label=y_tr, group_id=req_tr)
            val_pool = Pool(data=X_val, label=y_val, group_id=req_val)
            cb = CatBoostRanker(**params)
            cb.fit(tr_pool, eval_set=val_pool, early_stopping_rounds=100, verbose=100)
            cb.save_model(str(model_file))
            del tr_pool, val_pool
            gc.collect()
        else:
            cb = CatBoostRanker()
            cb.load_model(str(model_file))
        predict_fn = lambda X: cb.predict(X)

    elif family == "catboost_binary":
        from catboost import CatBoostClassifier, Pool
        model_file = model_dir / "model.cbm"
        if need_train:
            tr_pool = Pool(data=X_tr, label=y_tr)
            val_pool = Pool(data=X_val, label=y_val)
            cb = CatBoostClassifier(**params)
            cb.fit(tr_pool, eval_set=val_pool, early_stopping_rounds=80, verbose=100)
            cb.save_model(str(model_file))
            del tr_pool, val_pool
            gc.collect()
        else:
            cb = CatBoostClassifier()
            cb.load_model(str(model_file))
        predict_fn = lambda X: cb.predict_proba(X)[:, 1]

    elif family == "xgb_rank":
        import xgboost as xgb
        model_file = model_dir / "model.ubj"
        if need_train:
            # XGBRanker requires non-decreasing integer qid matching sorted request_id
            _, qid_tr = np.unique(req_tr, return_inverse=True)
            _, qid_val = np.unique(req_val, return_inverse=True)
            ranker = xgb.XGBRanker(**params)
            ranker.fit(
                X_tr,
                y_tr,
                qid=qid_tr,
                eval_set=[(X_val, y_val)],
                eval_qid=[qid_val],
                verbose=50,
            )
            ranker.save_model(str(model_file))
        else:
            ranker = xgb.XGBRanker()
            ranker.load_model(str(model_file))
        predict_fn = lambda X: ranker.predict(X)

    elif family == "xgb_binary":
        import xgboost as xgb
        model_file = model_dir / "model.ubj"
        if need_train:
            clf = xgb.XGBClassifier(**params)
            clf.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                verbose=50,
            )
            clf.save_model(str(model_file))
        else:
            clf = xgb.XGBClassifier()
            clf.load_model(str(model_file))
        predict_fn = lambda X: clf.predict_proba(X)[:, 1]

    else:
        raise ValueError(f"Unknown family: {family}")

    del X_tr, y_tr, req_tr, grp_tr
    gc.collect()

    val_scores = np.asarray(predict_fn(X_val), dtype=np.float32)
    val_ndcg = _eval_ndcg10_df(val_df.select("request_id", "item_id", "label"), val_scores, val_split_dir)
    _save_cand_preds(model_name, VAL_SLICE, val_df, val_scores)

    if need_train:
        meta = {
            "model_name": model_name,
            "family": family,
            "feature_cols": feature_cols,
            "val_m9_ndcg10_pos": val_ndcg,
            "train_seconds": time.perf_counter() - t0,
        }
        meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[{model_name}] val_m9 positive NDCG@10 = {val_ndcg:.6f} (elapsed {time.perf_counter() - t0:.1f}s)", flush=True)

    # Predict and cache dev1 & dev2 candidate scores if not already cached
    for sname in ("dev1", "dev2"):
        p_path = PREDS_DIR / model_name / f"{sname}.parquet"
        if p_path.exists() and not need_train:
            continue
        sdf, _ = _load_slice(sname, feature_cols, cache_dir=cache_dir, clip_age_14d=clip_age_14d)
        X_s = sdf.select(feature_cols).to_numpy().astype(np.float32)
        sc_s = np.asarray(predict_fn(X_s), dtype=np.float32)
        _save_cand_preds(model_name, sname, sdf, sc_s)
        del sdf, X_s, sc_s
        gc.collect()


def tune_ensemble_on_val(
    model_names: list[str],
    out_name: str = "gbdt_ensemble_v1",
    cache_dir: Path | None = None,
) -> dict[str, float]:
    """Learn regularized convex z-score blend weights across models strictly on val_m9."""
    val_df, _ = _load_slice(VAL_SLICE, cache_dir=cache_dir)
    val_keys = val_df.select("request_id", "item_id", "label")
    val_split_dir = ROOT / "artifacts/train_splits" / VAL_SLICE

    z_preds = {}
    for m in model_names:
        p = pl.read_parquet(PREDS_DIR / m / f"{VAL_SLICE}.parquet")
        joined = val_keys.join(p, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("score").fill_null(0.0)
        )
        z_preds[m] = _zscore_per_request(val_keys, joined["score"].to_numpy())
        nd = _eval_ndcg10_df(val_keys, z_preds[m], val_split_dir)
        print(f"  [val_m9] {m:24s} pos NDCG@10 = {nd:.6f}", flush=True)

    rng = np.random.default_rng(2027)
    mat = np.column_stack([z_preds[m] for m in model_names])
    # Start from uniform weights (shrunk toward equal weights across strong models)
    best_w = np.ones(len(model_names)) / len(model_names)
    best_nd = _eval_ndcg10_df(val_keys, mat @ best_w, val_split_dir)

    for _ in range(300):
        w = rng.dirichlet(np.ones(len(model_names)) * 2.5)
        nd = _eval_ndcg10_df(val_keys, mat @ w, val_split_dir)
        if nd > best_nd:
            best_nd = nd
            best_w = w
    for _ in range(2):
        for i in range(len(model_names)):
            for step in (-0.1, -0.05, 0.05, 0.1):
                w_cand = best_w.copy()
                w_cand[i] = max(0.0, w_cand[i] + step)
                if w_cand.sum() > 0:
                    w_cand /= w_cand.sum()
                    nd = _eval_ndcg10_df(val_keys, mat @ w_cand, val_split_dir)
                    if nd > best_nd:
                        best_nd = nd
                        best_w = w_cand

    weights = {m: float(w) for m, w in zip(model_names, best_w)}
    print(f"  [val_m9] {out_name} tuned weights={weights} | pos NDCG@10={best_nd:.6f}", flush=True)

    base_cache = cache_dir or LTR_CACHE
    for sname in (VAL_SLICE, "dev1", "dev2"):
        base = pl.read_parquet(base_cache / f"{sname}.parquet").select("request_id", "item_id").sort("request_id", maintain_order=True)
        ens_sc = np.zeros(base.height, dtype=np.float32)
        for m, w in weights.items():
            pm = pl.read_parquet(PREDS_DIR / m / f"{sname}.parquet")
            joined = base.join(pm, on=["request_id", "item_id"], how="left").with_columns(pl.col("score").fill_null(0.0))
            ens_sc += float(w) * _zscore_per_request(base, joined["score"].to_numpy())
        _save_cand_preds(out_name, sname, base, ens_sc)

    ens_dir = MODELS_DIR / out_name
    ens_dir.mkdir(parents=True, exist_ok=True)
    (ens_dir / "weights.json").write_text(json.dumps({"weights": weights, "val_m9_ndcg10_pos": best_nd}, indent=2))
    return weights


def export_top100_predictions(
    split_dir: Path,
    cand_scores_path: Path,
    out_path: Path,
    *,
    depth: int = CFG["retrieval_depth"],
) -> None:
    """Convert candidate scores Parquet into valid top-100 predictions Parquet with fresh_pop fallback."""
    req = pl.read_parquet(split_dir / "requests.parquet")
    blocked: dict[int, set[int]] = defaultdict(set)
    for u, it in pl.read_parquet(split_dir / "blocked.parquet").iter_rows():
        blocked[int(u)].add(int(it))

    scores_df = pl.read_parquet(cand_scores_path)
    ranked = (
        scores_df.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .group_by("request_id", maintain_order=False)
        .agg(pl.col("item_id").head(depth).alias("cands"))
    )
    cand_map = dict(ranked.iter_rows())

    # Fresh_pop fallback ensures 100% coverage & 0 avoidable short lists even if a request had <10 cands
    item_stats = build_or_load_item_stats(split_dir)
    pop_items, _ = retrieve_fresh_pop(req, item_stats, blocked, top_k=depth, loc_boost=1.5)

    final_ranks: list[list[int]] = []
    for (q, user, anchor), p_its in zip(
        req.select("request_id", "user_id", "anchor_item_id").iter_rows(), pop_items
    ):
        excl = blocked.get(int(user), set()) | {int(anchor)}
        cands = cand_map.get(q, [])
        res: list[int] = []
        seen: set[int] = set()
        for it in cands:
            if it not in excl and it not in seen:
                seen.add(it)
                res.append(it)
                if len(res) == depth:
                    break
        if len(res) < depth:
            for it in p_its:
                if it not in excl and it not in seen:
                    seen.add(it)
                    res.append(it)
                    if len(res) == depth:
                        break
        final_ranks.append(res)

    req.select("request_id").with_columns(
        pl.Series("item_ids", final_ranks, dtype=pl.List(pl.Int32))
    ).write_parquet(out_path)
