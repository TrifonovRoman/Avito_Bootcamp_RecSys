"""Offline comparisons with user-clustered paired bootstrap vs SetRank."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from growth_behavior import ART, OUT, SPLITS, C, I, K, Q, U, directory, requests

from recsys.data import GROUP

DEST = OUT / "comparison"
BASE = ["setrank_v2", "lgbm_extratrees", "lgbm_binary_v2", "lgbm_lambdarank"]


def scorefile(s, m):
    root = ART / "ltr_preds" if m in BASE else OUT
    return pl.read_parquet(root / m / f"{s}.parquet", columns=K + ["score"]).rename(
        {"score": m}
    )


def check(x, s):
    d = directory(s)
    req = requests(s)
    if x.select(K).is_duplicated().any() or x[Q].n_unique() != len(req):
        raise ValueError("Missing request or duplicate key")
    rows = x.select(K).join(req, on=Q, how="left")
    bad = rows.filter(C(U).is_null() | (C(I) == C("anchor_item_id")))
    cat = pl.scan_parquet(d / "catalog/*.parquet").select(I, *GROUP)
    if (
        len(bad)
        or len(rows.join(pl.read_parquet(d / "blocked.parquet"), on=[U, I], how="semi"))
        or len(
            rows.lazy()
            .join(cat, on=[I, *GROUP], how="anti")
            .collect(engine="streaming")
        )
    ):
        raise ValueError("Invalid candidates")


def evaluate(x, s, col):
    if not x[col].is_finite().all() or x[col].null_count():
        raise ValueError(col)
    t = pl.read_parquet(directory(s) / "targets.parquet")
    order = (
        x.select(*K, col)
        .sort([Q, col, I], descending=[False, True, False])
        .with_columns(pos=C(I).cum_count().over(Q))
    )
    r = t.join(order, on=K, how="left").with_columns(C("pos").fill_null(999999))
    hits = C("pos") <= 10
    gain = pl.when(hits).then(1 / (C("pos") + 1).log(2)).otherwise(0)
    perf = r.group_by(Q).agg(
        gain.sum().alias("dcg"),
        pl.len().alias("n"),
        (C("pos") <= 100).mean().alias("r100"),
        (C("pos") < 999999).mean().alias("pool"),
        hits.sum().alias("hits"),
    )
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
    perf = perf.with_columns(
        ndcg=pl.Series(
            perf["dcg"].to_numpy() / ideal[np.minimum(perf["n"].to_numpy(), 10)]
        )
    )
    return requests(s).select(Q, U).join(perf, on=Q).sort(Q)


def interval(delta, users):
    _, idx = np.unique(users, return_inverse=True)
    totals = np.bincount(idx, weights=delta)
    counts = np.bincount(idx)
    draw = np.random.default_rng(2027).integers(len(totals), size=(4000, len(totals)))
    return np.quantile(
        totals[draw].sum(1) / counts[draw].sum(1), [0.025, 0.975]
    ).tolist()


def features(s, sources, union):
    x = pl.read_parquet(OUT / f"behavior/{s}.parquet")
    if union:
        x = pl.concat([x, pl.read_parquet(OUT / f"behavior/extra_{s}.parquet")])
    for m in BASE + sources:
        if m == "sessions":
            a = pl.read_parquet(OUT / m / f"{s}.parquet")
            a = a.select(
                K + [z for z in a.columns if z.startswith("sess_")] + ["score"]
            ).rename({"score": m})
        elif m == "full":
            a = pl.read_parquet(OUT / f"tower/full_{s}.parquet").rename({"score": m})
        else:
            a = scorefile(s, m)
        x = x.join(a, on=K, how="left", coalesce=True, validate="1:1")
        if x[m].null_count() and not union:
            raise ValueError(m)
    x = x.with_columns(C("lgbm_binary_v2").clip(1e-8, 1 - 1e-8).log())
    names = BASE + sources
    x = x.with_columns(
        [
            ((C(m) - C(m).mean().over(Q)) / (C(m).std(ddof=0).over(Q) + 1e-6)).alias(
                "z_" + m
            )
            for m in names
        ]
    )
    x = x.with_columns(
        mix=0.35 * C("z_setrank_v2") + 0.65 * C("z_lgbm_extratrees"),
        consensus=pl.mean_horizontal(["z_" + m for m in BASE + ["experts"]]),
    )
    return x.sort(K)


def run(sources, union):
    start = time.monotonic()
    DEST.mkdir(exist_ok=True, parents=True)
    tr = features("val_m9", sources, union)
    names = [c for c in tr.columns if c not in K]
    y = (
        tr.select(K)
        .join(
            pl.read_parquet(directory("val_m9") / "targets.parquet").with_columns(y=1),
            on=K,
            how="left",
            maintain_order="left",
        )["y"]
        .fill_null(0)
        .to_numpy()
    )
    if union:
        # Uniform subsampling of negatives, independent of source and group.
        mask = (y > 0) | (np.random.default_rng(2027).random(len(y)) < 0.2)
        tr = tr.filter(mask)
        y = y[mask]
    X = tr.select(names).to_numpy().astype("f", copy=False)
    del tr
    models = []
    for seed, leaves in [(2027, 8), (2028, 15)]:
        model = lgb.LGBMClassifier(
            n_estimators=115,
            learning_rate=0.065,
            num_leaves=leaves,
            min_child_samples=140,
            reg_lambda=3,
            colsample_bytree=0.65,
            subsample=0.85,
            subsample_freq=1,
            random_state=seed,
            n_jobs=2,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(X, y, feature_name=names)
        model.booster_.save_model(DEST / f"model_{seed}.txt")
        models.append(model.booster_)
    del X
    results = {}
    for s in SPLITS[1:]:
        x = features(s, sources, union)
        check(x, s)
        X = x.select(names).to_numpy().astype("f", copy=False)
        x = x.with_columns(
            stack=pl.Series(
                np.mean(
                    [m.predict(X, raw_score=True, num_threads=2) for m in models],
                    axis=0,
                )
            )
        )
        x = x.with_columns(
            smooth=0.55 * C("stack") + 0.45 * (C("consensus").fill_null(-2) * 1.5 - 5.5)
        )
        cols = ["setrank_v2", "mix", "consensus"] + sources + ["stack", "smooth"]
        x.select(K + cols).write_parquet(DEST / f"{s}.parquet")
        results[s] = {}
        for m in cols:
            p = evaluate(x.filter(C(m).is_not_null()), s, m)
            if m == "setrank_v2":
                ref = p["ndcg"].to_numpy()
            delta = p["ndcg"].to_numpy() - ref
            stat = {
                "ndcg": p["ndcg"].mean(),
                "r100": p["r100"].mean(),
                "pool": p["pool"].mean(),
                "hits": p["hits"].sum(),
                "delta": delta.mean(),
                "ci": interval(delta, p[U].to_numpy()),
            }
            print(
                s,
                m,
                *(round(v, 5) for v in list(stat.values())[:-1]),
                np.round(stat["ci"], 5),
                flush=True,
            )
            results[s][m] = stat
    results["seconds"] = time.monotonic() - start
    (DEST / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", action="store_true")
    parser.add_argument("--union", action="store_true")
    args = parser.parse_args()
    if args.union:
        DEST = OUT / "union"
    elif args.sessions:
        DEST = OUT / "same_pool"
    run(
        ["experts", "tower"]
        + (["tower/hard", "full"] if args.union else [])
        + (["sessions"] if args.sessions or args.union else []),
        args.union,
    )
