"""Top-weighted LambdaRank on competing shortlists from each source."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
import json

import lightgbm as lgb
import numpy as np
import polars as pl
from growth_behavior import OUT, SPLITS, C, K, Q, U, directory
from growth_compare import evaluate, interval

DEST = OUT / "head"
MODELS = [
    "setrank_v2",
    "experts",
    "tower/hard",
    "sessions",
    "full",
    "lgbm_extratrees",
    "lgbm_binary_v2",
]


def matrix(s):
    from growth_compare import scorefile

    x = pl.read_parquet(OUT / f"behavior/{s}.parquet", columns=K)
    x = pl.concat(
        [x, pl.read_parquet(OUT / f"behavior/extra_{s}.parquet", columns=K)]
    ).sort(K)
    for m in MODELS:
        if m == "full":
            a = pl.read_parquet(OUT / f"tower/full_{s}.parquet").rename({"score": m})
        elif m == "sessions":
            a = (
                pl.read_parquet(OUT / f"sessions/{s}.parquet")
                .drop("base")
                .rename({"score": m})
            )
        else:
            a = scorefile(s, m)
        if m == "lgbm_binary_v2":
            a = a.with_columns(C(m).clip(1e-8, 1).log())
        x = x.join(a, on=K, how="left", maintain_order="left")
        x = x.with_columns(
            C(m).rank("ordinal", descending=True).over(Q).alias("r_" + m),
            (C(m) - C(m).max().over(Q)).alias("d_" + m),
        )
    x = x.filter(
        pl.any_horizontal(
            [C("r_" + m) <= (35 if m == "setrank_v2" else 15) for m in MODELS]
        )
    )
    b = pl.concat(
        [
            pl.scan_parquet(OUT / f"behavior/{prefix}{s}.parquet")
            for prefix in ("", "extra_")
        ]
    )
    b = b.join(x.lazy().select(K), on=K, how="semi").collect(engine="streaming")
    x = x.join(b, on=K, how="left").sort(K)
    return x.with_columns(
        rfusion=pl.sum_horizontal([1 / (3 + C("r_" + m)) for m in MODELS]),
        favboost=C("saved_flag") * C("buyer_saved_conversion"),
    )


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    train = matrix("val_m9")
    names = train.columns[2:]
    assert train.columns[:2] == K
    y = (
        train.select(K)
        .join(
            pl.read_parquet(directory("val_m9") / "targets.parquet").with_columns(y=1),
            on=K,
            how="left",
            maintain_order="left",
        )["y"]
        .fill_null(0)
        .to_numpy()
    )
    sizes = train[Q].rle().struct.field("len").to_numpy()
    print(train.shape, y.sum(), flush=True)
    data = lgb.Dataset(
        train.select(names).to_numpy().astype("f"),
        label=y,
        group=sizes,
        feature_name=names,
        free_raw_data=False,
    )
    del train
    models = []
    for seed, depth in [(2027, 5), (2028, 12)]:
        m = lgb.train(
            {
                "objective": "lambdarank",
                "lambdarank_truncation_level": depth,
                "num_leaves": 9,
                "learning_rate": 0.045,
                "min_data_in_leaf": 150,
                "lambda_l2": 10,
                "feature_fraction": 0.65,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "num_threads": 2,
                "seed": seed,
                "deterministic": True,
                "force_col_wise": True,
                "verbosity": -1,
            },
            data,
            num_boost_round=100,
        )
        m.save_model(DEST / f"rank_{depth}.txt")
        models.append(m)
    stats = {}
    for s in SPLITS[1:]:
        x = matrix(s)
        score = np.mean(
            [
                m.predict(x.select(names).to_numpy().astype("f"), num_threads=2)
                for m in models
            ],
            axis=0,
        )
        x = x.select(*K, "setrank_v2").with_columns(rank=pl.Series(score))
        x = x.with_columns(residual=C("setrank_v2").fill_null(-8) + C("rank"))
        union = pl.read_parquet(OUT / f"union/{s}.parquet")
        x = (
            union.select(*K, "stack", "setrank_v2", "mix")
            .join(x.drop("setrank_v2"), on=K, how="left")
            .with_columns(C("rank", "residual").fill_null(-100))
        )
        x = x.with_columns(
            combined=C("stack") + C("rank"),
            old_mix_plus_rank=C("mix").fill_null(-2) + C("rank") * 0.5,
        )
        x.write_parquet(DEST / f"{s}.parquet")
        stats[s] = {}
        for m in ["setrank_v2", "rank", "residual", "combined", "old_mix_plus_rank"]:
            p = evaluate(x.filter(C(m).is_not_null()), s, m)
            if m == "setrank_v2":
                ref = p["ndcg"].to_numpy()
            vals = p["ndcg"].to_numpy()
            stats[s][m] = [vals.mean(), *interval(vals - ref, p[U].to_numpy())]
            print(s, m, stats[s][m])
    (DEST / "metrics.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run()
