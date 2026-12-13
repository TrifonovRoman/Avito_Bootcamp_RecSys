"""Separate seen/unseen contact models with history-only session features.

Run from project root after preparing ltr_cache_v2 and the corresponding splits.
Dev outputs cover positive requests only, for offline comparisons.
"""

import argparse
import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize

A = Path("artifacts")
BASE = A / "growth/experts"
OUT = BASE
EXTENDED = False
Q, I, U, T = "request_id", "item_id", "user_id", "event_time_offset_us"
K = [Q, I]
C = pl.col
TRAIN = [f"train_m{d}" for d in range(14, 9, -1)]
EVAL = ["val_m9", "dev1", "dev2"]
COMMON = [
    "cov_sc",
    "cov_short",
    "cov_24h",
    "cov_msg",
    "cov_anc",
    "rp3_sc",
    "rp3m_sc",
    "rp3mu_sc",
    "rp3a_sc",
    "ease_sc",
    "emb_sc",
    "pop_sc",
    "n_hits",
    "rrf_sc",
    "best_ir",
    "cos_anc",
    "cos_grp",
    "cos_glob",
    "views_6h",
    "views_24h",
    "views_72h",
    "views_7d",
    "views_14d",
    "favs_24h",
    "favs_7d",
    "favs_14d",
    "msgs_24h",
    "msgs_7d",
    "msgs_14d",
    "uniq_users_24h",
    "uniq_users_14d",
    "recency_hours",
    "age_hours",
    "conv_rate",
    "fav_rate",
    "fresh_score",
    "u_total_events",
    "ug_views",
    "ug_favs",
    "ug_msgs",
    "ug_n_uniq",
    "u_loc_aff",
    "grp_n_items_log",
    "grp_mean_conv",
    "cand_loc_share",
    "same_location",
    "anchor_hours_ago",
    "msgs_per_fav",
    "views_per_user_14d",
    "vel_6h_24h",
    "vel_24h_7d",
    "cand_vs_anc_log_views",
    "cand_vs_anc_conv",
    "cand_rel_views_grp",
    "req_n_seen_cands",
    "rrf_sc_req_z",
    "rp3_sc_req_z",
    "cov_sc_req_z",
    "cos_anc_req_z",
    "fresh_score_req_z",
    "cos_last1_grp",
    "cos_last3_grp",
    "cos_user_favs",
    "cos_user_msgs",
    "cos_max_user_grp",
    "i2v_cos_anc",
    "i2v_cos_grp",
    "i2v_cos_last3",
    "i2v_cos_msg",
    "anc_cov_short",
    "anc_cov_24h",
    "anc_cov_msg",
    "cov_from_u_msgs",
    "cov_from_u_favs",
    "anc_fresh_score",
    "anc_msgs_14d",
    "anc_views_24h",
    "u_msg_rate",
    "u_fav_rate",
    "ug_hours_since_last_msg",
    "u_events_after_anc",
    "ug_events_after_anc",
    "cand_views_diff_u_pref",
    "rp3_msg_lift",
    "cov_msg_lift",
    "live_conv_24h",
    "live_fav_24h",
    "req_max_pers_sc",
    "req_n_fav_cands",
    "req_n_repeat_cands",
    "req_max_rp3_sc",
    "cand_rrf_minus_seen",
    "cand_rp3_minus_seen",
    "cos_max_user_grp_req_z",
    "cov_msg_req_z",
    "anc_cov_msg_req_z",
]
PERSONAL = [
    "pers_sc",
    "pers_ir",
    "ui_n_views",
    "ui_n_favs",
    "ui_views_1h",
    "ui_views_6h",
    "ui_views_24h",
    "ui_rec_rank_grp",
    "ui_hours_since_last",
    "ui_hours_since_first",
    "ui_hours_since_fav",
    "ui_view_span_h",
    "dt_from_anchor_h",
    "share_ug_views",
    "pers_sc_req_z",
    "ui_hours_since_last_req_z",
]


def folder(s):
    return Path("data/processed") / s if s.startswith("dev") else A / "train_splits" / s


def sessions(s, keys):
    base = folder(s)
    req = pl.read_parquet(base / "requests.parquet", columns=[Q, U])
    ui = keys.join(req, on=Q)
    h = (
        pl.scan_parquet(base / "user_history.parquet")
        .select(U, I, T, "event_type")
        .filter(C(U).is_in(ui[U].unique().to_list()))
        .collect()
    )
    # Equal timestamps do not define an ordering. Compute pauses across distinct seconds.
    times = h.select(U, T).unique().sort(U, T)
    user = times[U].to_numpy()
    sec = times[T].to_numpy() // 1000000
    gaps = np.diff(sec)
    new = (gaps > 1800) | (user[1:] != user[:-1])
    sess = np.cumsum(np.r_[True, new], dtype=np.int32)
    dwell = np.r_[np.where(new, np.nan, gaps), np.nan].astype(np.float32)
    extra = []
    if EXTENDED:
        msgs = (
            h.filter(C("event_type") == "first_text_message")
            .select(U, T)
            .unique()
            .with_columns(msg_time=C(T))
        )
        times = times.join(
            msgs, on=[U, T], how="left", maintain_order="left"
        ).with_columns(
            since_msg=(C(T) - C("msg_time").forward_fill().over(U)) / 1e6,
            until_msg=(C("msg_time").backward_fill().over(U) - C(T)) / 1e6,
            ordinal=C(T).rank("ordinal", descending=True).over(U),
        )
        extra = [
            C("since_msg").last().alias("msg_before"),
            C("until_msg").last().alias("msg_after"),
            C("until_msg").min().alias("min_msg_after"),
            C("ordinal").last().alias("event_rank"),
            (C("ordinal").first() - C("ordinal").last()).alias("activity_span"),
            (C("ordinal").diff().abs().max()).alias("max_intervening"),
            C("pause").mean().alias("mean_pause"),
            C("pause")
            .filter(C("event_type") == "favorite")
            .last()
            .alias("favorite_pause"),
            C("pause").filter(C("event_type") == "view").last().alias("view_pause"),
            C("from_end")
            .filter(C("event_type") == "favorite")
            .last()
            .alias("favorite_from_end"),
            C(T).diff().min().truediv(1e6).alias("min_gap"),
            C(T).diff().max().truediv(1e6).alias("max_gap"),
        ]
    times = times.with_columns(
        session=pl.Series(sess), pause=pl.Series(dwell, nan_to_null=EXTENDED)
    ).with_columns(
        from_end=C(T).rank("ordinal", descending=True).over("session"),
        recent_session=C("session").max().over(U) - C("session"),
        typical=C("pause").median().over(U),
    )
    h = h.join(ui, on=[U, I]).join(times, on=[U, T]).sort(T)
    return (
        h.group_by(K)
        .agg(
            *extra,
            C("session").n_unique().alias("n_sessions"),
            C("recent_session").min().alias("ago_sessions"),
            C("pause").last().alias("last_pause"),
            C("pause").max().alias("max_pause"),
            C("pause").sum().alias("sum_pause"),
            *(
                [C("pause").is_null().sum().alias("last_in_session")]
                if EXTENDED
                else []
            ),
            C("from_end").last().alias("from_end"),
            C("from_end").min().alias("closest_end"),
            (C("pause").max() / (1 + C("typical").first())).alias("pause_relative"),
            (C("recent_session") == 0).sum().alias("latest_hits"),
        )
        .with_columns(pl.exclude(K).cast(pl.Float32))
    )


def load(s, seen):
    fields = COMMON + (PERSONAL if seen else [])
    train = s in TRAIN
    a = pl.scan_parquet(A / f"ltr_cache_v2/{s}.parquet").filter(
        C("is_seen") == int(seen)
    )
    if train:
        # Estimate probabilities separately on unsampled validation rows.
        modulus = 2 if (EXTENDED and seen) else 6
        a = a.filter((C("label") == 1) | (pl.struct(K).hash(seed=2027) % modulus == 0))
    if s.startswith("dev"):
        ids = pl.read_parquet(folder(s) / "targets.parquet")[Q].unique().to_list()
        a = a.filter(C(Q).is_in(ids))
    df = (
        a.select(K + fields + (["label"] if train else []))
        .collect()
        .with_columns(C("age_hours").clip(upper_bound=336))
    )
    if seen:
        # Compute session features on full histories even for subsampled pairs.
        df = df.join(sessions(s, df.select(K)), on=K, how="left")
    return df


def fit(seen):
    rows = []
    for s in TRAIN:
        rows.append(load(s, seen).drop(K))
        print("training table", s, seen, len(rows[-1]), flush=True)
    df = pl.concat(rows)
    del rows
    x = df.drop("label")
    params = {
        "objective": "binary",
        "learning_rate": 0.063,
        "num_leaves": 19,
        "min_data_in_leaf": 180,
        "max_bin": 63,
        "lambda_l2": 3,
        "feature_fraction": 0.74,
        "num_threads": 2,
        "seed": 2027,
        "force_col_wise": True,
        "verbosity": -1,
    }
    dataset = lgb.Dataset(
        x.to_numpy(), label=df["label"].to_numpy(), feature_name=x.columns
    )
    model = lgb.train(params, dataset, num_boost_round=145)
    model.save_model(OUT / f"expert_{seen}.txt")
    return model


def run(seen):
    model = fit(seen)
    gc.collect()
    for s in EVAL:
        x = load(s, seen)
        predictions = np.concatenate(
            [
                model.predict(
                    part.select(model.feature_name()).to_numpy(),
                    raw_score=True,
                    num_threads=2,
                )
                for part in x.iter_slices(60000)
            ]
        )
        x.select(K).with_columns(
            raw=pl.Series(predictions), seen=pl.lit(int(seen))
        ).write_parquet(OUT / f"{s}_{seen}.parquet")
        print("scored", s, seen, len(x), flush=True)
        del x
        gc.collect()


def read(s):
    targets = pl.read_parquet(folder(s) / "targets.parquet").select(K)
    df = pl.concat(
        [
            pl.read_parquet(OUT / f"{s}_True.parquet"),
            pl.read_parquet(BASE / f"{s}_False.parquet"),
        ]
    )
    df = df.join(targets.with_columns(hit=pl.lit(1)), on=K, how="left").with_columns(
        C("hit").fill_null(0)
    )
    return df, targets


def calibrate():
    val, _ = read("val_m9")
    # Platt calibration per expert. Fit on m9 only, never on dev.
    weights = []
    for v in (0, 1):
        a = val.filter(C("seen") == v)
        x = a["raw"].to_numpy()
        y = a["hit"].to_numpy()

        def loss(w, x=x, y=y):
            z = x * w[0] + w[1]
            return np.mean(np.logaddexp(0, z) - y * z) * 1000

        weights.append(minimize(loss, [1, -np.log(6)], method="BFGS").x.tolist())
    print("calibration", weights, flush=True)
    (OUT / "platt.json").write_text(json.dumps(weights))
    return weights


def report(s, w):
    df, t = read(s)
    coef = np.array(w)[df["seen"].to_numpy()]
    logits = coef[:, 0] * df["raw"].to_numpy() + coef[:, 1]
    df = df.with_columns(score=pl.Series(logits))
    df.select(*K, "score").write_parquet(OUT / f"{s}.parquet")
    metrics(df, s, t)


def metrics(df, s, t):
    disc = np.r_[0, 1 / np.log2(np.arange(2, 12))]
    ideal = t.group_by(Q).len()
    ideal = ideal.with_columns(
        idcg=pl.Series(disc.cumsum()[ideal["len"].to_numpy().clip(max=10)])
    )
    for name in ["raw", "score"]:
        hits = (
            df.sort([Q, name, I], descending=[False, True, False])
            .with_columns(rank=C(I).cum_count().over(Q))
            .filter((C("hit") == 1) & (C("rank") <= 10))
            .join(ideal, on=Q)
        )
        gain = disc[hits["rank"].to_numpy()] / hits["idcg"].to_numpy() / len(ideal)
        print(
            s,
            name,
            "ndcg",
            gain.sum(),
            "seen",
            gain[hits["seen"].to_numpy() == 1].sum(),
            flush=True,
        )


def gate_data(s):
    """Predict query-specific seen mass conditional on finding a positive."""
    context = pl.read_parquet(A / f"growth/behavior/{s}.parquet")
    cols = [name for name in context.columns if name.startswith(("buyer_", "intent_"))]
    pred = pl.read_parquet(A / f"ltr_preds/setrank_v2/{s}.parquet").join(
        context.select(*K, "seen", *cols), on=K
    )
    targets = pl.read_parquet(folder(s) / "targets.parquet").select(K)
    pred = pred.join(
        targets.with_columns(hit=pl.lit(1)), on=K, how="left"
    ).with_columns(C("hit").fill_null(0))
    seen = C("seen") == 1
    sums = (
        pred.group_by(Q)
        .agg(
            pl.col(cols).first(),
            C("seen").sum().alias("count_seen"),
            C("score").filter(seen).max().alias("max_seen"),
            C("score").filter(~seen).max().alias("max_unseen"),
            C("score").exp().filter(seen).sum().alias("score_seen"),
            C("score").exp().filter(~seen).sum().alias("score_unseen"),
            C("hit").filter(seen).sum().alias("hits_seen"),
            C("hit").filter(~seen).sum().alias("hits_unseen"),
        )
        .with_columns(
            pl.col(*cols, "count_seen").log1p(),
            offset=((C("score_seen") + 1e-9) / (C("score_unseen") + 1e-9)).log(),
        )
    )
    fields = cols + ["count_seen", "max_seen", "max_unseen", "offset"]
    x = sums.select(fields).fill_null(0).to_numpy().astype(np.float64)
    return pred.select(*K, "score", "seen", "hit"), targets, sums, x, fields


def gate():
    from scipy.special import expit
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    for s in EVAL:
        df, t, stats, x, fields = gate_data(s)
        if s == "val_m9":
            scaler.fit(x)
        x = np.column_stack([scaler.transform(x).clip(-4, 4), np.ones(len(x))])
        if s == "val_m9":
            # Sum of exponentiated logits per group gives the default odds.
            # Only adjust these odds, without changing either within-group rank.
            count = (stats["hits_seen"] + stats["hits_unseen"]).to_numpy()
            y = stats["hits_seen"].to_numpy() / np.maximum(count, 1)
            mask = (
                (count > 0)
                & (stats["score_seen"].to_numpy() > 0)
                & (stats["score_unseen"].to_numpy() > 0)
            )
            offset = stats["offset"].to_numpy()

            def obj(w, x=x, offset=offset, y=y, mask=mask):
                z = x @ w + offset
                loss = ((np.logaddexp(0, z) - y * z) * mask).sum() + 100 * w @ w
                grad = x.T @ ((expit(z) - y) * mask) + 200 * w
                return loss, grad

            res = minimize(obj, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
            if not res.success:
                raise RuntimeError(res.message)
            weights = res.x
            (OUT / "gate.json").write_text(
                json.dumps(
                    {
                        "fields": fields,
                        "mean": scaler.mean_.tolist(),
                        "std": scaler.scale_.tolist(),
                        "weights": weights.tolist(),
                    }
                )
            )
        adjust = stats.select(Q).with_columns(shift=pl.Series(x @ weights))
        df = df.join(adjust, on=Q).with_columns(
            raw=C("score"), score=C("score") + C("seen") * C("shift")
        )
        df.select(*K, "score").write_parquet(OUT / f"{s}.parquet")
        metrics(df, s, t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--extended",
        action="store_true",
        help="Run after the baseline, reusing the unseen expert. Add message and pause features, sample half the seen negatives.",
    )
    modes.add_argument(
        "--gate",
        action="store_true",
        help="Adjust SetRank with query-specific seen bias, requires growth_behavior.py.",
    )
    args = parser.parse_args()
    if args.gate:
        OUT = BASE / "gate"
        OUT.mkdir(parents=True, exist_ok=True)
        gate()
        raise SystemExit(0)
    EXTENDED = args.extended
    if EXTENDED:
        OUT = BASE / "extended"
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    for seen in [True] if EXTENDED else [True, False]:
        run(seen)
        gc.collect()
    weights = calibrate()
    for s in EVAL:
        report(s, weights)
    print("seconds", time.monotonic() - start)
