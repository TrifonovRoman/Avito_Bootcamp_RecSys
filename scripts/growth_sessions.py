"""Session retrieval on positive requests, after caching v2 LTR and SetRank scores.

Run with: python scripts/growth_sessions.py val_m9 dev1 dev2 --stack
Event partitions contain only the union of the three allowed historical windows.
Targets select the evaluation cohort. No target item or label enters retrieval.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import polars as pl

from recsys.data import CACHE, DAY, GROUP, MESSAGE, ROOT, TIME

OUT = ROOT / "artifacts/growth/sessions"
ART = ROOT / "artifacts"
Q, I, U, A, L = "request_id", "item_id", "user_id", "anchor_item_id", "location_id"
C = pl.col
K = [Q, I]
F = ["sess_knn", "sess_next", "sess_msg"]


def partition(first_day=-23):
    # A single event cache, independently truncated *before* sessionization per split.
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "events"
    if not dest.exists():
        import tempfile

        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            parts = pl.PartitionBy(temp, key={"part": C(U) % 48}, include_key=False)
            (
                pl.scan_parquet(CACHE / "shards/shard=*/*.parquet")
                .filter(C(TIME).is_between(first_day * DAY, -4 * DAY))
                .select(
                    U,
                    I,
                    *GROUP,
                    (C(TIME) // 1000000).cast(pl.Int32).alias("t"),
                    pl.when(C("event_type") == MESSAGE)
                    .then(3)
                    .when(C("event_type") == "favorite")
                    .then(2)
                    .otherwise(1)
                    .cast(pl.Int8)
                    .alias("kind"),
                )
                .sink_parquet(
                    parts, mkdir=True, compression="lz4", row_group_size=80000
                )
            )
            Path(temp).rename(dest)
    return sorted(dest.glob("part=*/*.parquet"))


def lookup(path, seeds, cutoff):
    # Session break after 30 minutes of inactivity in this microcat/region.
    ev = (
        pl.scan_parquet(path)
        .filter(C("t").is_between(cutoff - 14 * 86400, cutoff))
        .collect()
        .sort([U, *GROUP, "t", I, "kind"])
        .with_row_index("j")
        .with_columns(
            sid=(
                pl.any_horizontal([C(k) != C(k).shift() for k in (U, *GROUP)])
                | (C("t").diff() > 1800)
            )
            .fill_null(True)
            .cast(pl.UInt32)
            .cum_sum()
        )
    )
    # Match the whole set of seeds to a neighbor session. Exclude self.
    m = (
        ev.select(I, U, "t", "sid", "j")
        .join(seeds, on=I)
        .filter(C(U) != C("owner"))
        .group_by("rid", "sid", I)
        .agg(C("w").first(), C("t").max(), C("j").max())
        .group_by("rid", "sid")
        .agg(
            C("w").sum().alias("sim"),
            C("t").max().alias("ref"),
            C("j").max().alias("pos"),
            pl.len().alias("common"),
        )
    )
    if not len(m):
        return None
    # Downweight long sessions, upweight multiple matches and high-intent events.
    ne = (
        ev.select("sid", I, "j", "t", "kind")
        .join(m, on="sid", how="semi")
        .with_columns(n=pl.len().over("sid"))
        .filter(C("n") <= 160)
    )
    a = (
        m.join(ne, on="sid")
        .with_columns(
            dt=C("t") - C("ref"), dx=C("j").cast(pl.Int32) - C("pos").cast(pl.Int32)
        )
        .with_columns(
            weight=(
                C("sim")
                * C("common").sqrt()
                * ((C("t") - cutoff) / 432000).exp()
                / ((C("n") + 3).sqrt() * (1 + C("dx").abs() / 15))
            ).cast(pl.Float32)
        )
    )
    return a.group_by("rid", I).agg(
        (C("weight") * C("kind")).sum().alias("sess_knn"),
        pl.when(C("dt") > 0)
        .then(C("weight") * (1 + C("dx").clip(lower_bound=0)) ** (-0.7))
        .otherwise(0)
        .sum()
        .cast(pl.Float32)
        .alias("sess_next"),
        pl.when((C("kind") == 3) & (C("dt") > 0))
        .then(C("weight"))
        .otherwise(0)
        .sum()
        .alias("sess_msg"),
    )


def build(split, first_day=-23):
    start = time.monotonic()
    paths = partition(first_day)
    folder = (
        (CACHE / split) if split.startswith("dev") else ART / "train_splits" / split
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    cutoff = manifest["cutoff_us"] // 1000000
    assert (first_day + 14) * 86400 <= cutoff <= -4 * 86400
    targets = pl.read_parquet(folder / "targets.parquet")
    req = (
        pl.read_parquet(folder / "requests.parquet")
        .join(targets, on=Q, how="semi")
        .with_row_index("rid")
    )
    hist = pl.read_parquet(folder / "user_history.parquet").join(req, on=[U, *GROUP])
    stat_path = ART / "cache" / manifest["signature"]["split"] / "item_stats.parquet"
    stats = (
        pl.scan_parquet(stat_path)
        .select(
            I,
            *GROUP,
            L,
            "uniq_users_14d",
            "views_24h",
            "views_6h",
            "msgs_24h",
            "favs_24h",
            "age_hours",
            "recency_hours",
            "fresh_score",
        )
        .join(req.lazy().select(*GROUP), on=GROUP, how="semi")
        .collect(engine="streaming")
    )
    seeds = (
        hist.group_by("rid", U, I)
        .agg(
            C(TIME).max().alias("last"),
            (C("event_type") == "favorite").max().alias("fav"),
            (C("event_type") == MESSAGE).max().alias("msg"),
        )
        .sort(["rid", "last", I], descending=[False, True, False])
        .group_by("rid", maintain_order=True)
        .head(15)
        .join(stats.select(I, "uniq_users_14d"), on=I)
        .select(
            "rid",
            C(U).alias("owner"),
            I,
            (
                ((C("last") / 1e6 - cutoff) / 86400).exp()
                * (1 + C("fav") * 0.65 + C("msg") * 0.9)
                / (C("uniq_users_14d") + 2).pow(0.52)
            )
            .cast(pl.Float32)
            .alias("w"),
        )
    )
    batches = []
    print(split, len(req), len(seeds), len(stats), flush=True)
    tmp = OUT / f"{split}_parts"
    tmp.mkdir(exist_ok=True)
    for j, path in enumerate(paths):
        piece = lookup(path, seeds, cutoff)
        if piece is not None:
            piece.write_parquet(tmp / f"{j}.parquet")
            batches.append(tmp / f"{j}.parquet")
        if j % 8 == 7:
            print(split, j + 1, round(time.monotonic() - start, 2), flush=True)
    combine(split, req, stats, hist, folder, batches, targets)


def combine(split, req, stats, hist, folder, batches, targets):
    # Keep scores for the original pool and return extra, eligible candidates.
    keys = ["rid", I]
    ltr_p = ART / f"ltr_cache_v2/{split}.parquet"
    if not ltr_p.exists():
        ltr_p = ART / f"ltr_cache/{split}.parquet"
    base = (
        pl.scan_parquet(ltr_p)
        .select(K)
        .join(req.lazy().select(Q, "rid"), on=Q)
        .select(keys)
        .collect(engine="streaming")
        .with_columns(base=pl.lit(True))
    )
    block = pl.read_parquet(folder / "blocked.parquet").join(req, on=U).select(keys)
    posterior = (
        (C("msgs_24h") + C("favs_24h") * 0.25 + 0.35) / (C("views_24h") + 9)
    ).clip(upper_bound=0.5)
    stats = stats.with_columns(
        sess_local=(
            posterior.sqrt()
            * (1 + C("views_6h") + 0.12 * C("views_24h")).log1p()
            * (-C("recency_hours") / 24).exp()
            * (1 + 1.2 * (-C("age_hours") / 24).exp())
        ).cast(pl.Float32)
    )
    locations = (
        hist.drop_nulls(L)
        .group_by("rid", L)
        .agg((pl.len() + 6 * (C(A) == C(I)).any().cast(pl.Int32)).alias("freq"))
        .with_columns(
            sess_geo=(C("freq") / C("freq").sum().over("rid")).cast(pl.Float32)
        )
        .select("rid", L, "sess_geo")
    )
    loc = [*GROUP, L]
    top_local = (
        stats.filter(C("sess_local") > 0)
        .select(*loc, I, "sess_local")
        .join(locations.select(L), on=L, how="semi")
        .sort(["sess_local", I], descending=[True, False])
        .group_by(loc)
        .head(120)
    )
    geo = (
        locations.sort(["sess_geo", L], descending=[True, False])
        .group_by("rid")
        .head(2)
        .join(req, on="rid")
        .join(top_local, on=loc)
        .select(keys)
    )
    out = []
    for low in range(0, len(req), 550):
        valid = C("rid").is_between(low, low + 549)
        graph = (
            pl.scan_parquet(batches)
            .filter(valid)
            .group_by(keys)
            .agg(C(F).cast(pl.Float64).sum().cast(pl.Float32))
            .collect()
        )
        cand = (
            pl.concat(
                [base.filter(valid).select(keys), graph.select(keys), geo.filter(valid)]
            )
            .unique()
            .join(req.select("rid", *GROUP, A, Q), on="rid")
            .filter(C(I) != C(A))
            .join(block, on=keys, how="anti")
            .join(stats, on=[I, *GROUP])
            .join(graph, on=keys, how="left")
            .join(locations, on=["rid", L], how="left")
            .join(base.filter(valid), on=keys, how="left")
            .with_columns(C(*F, "sess_geo").fill_null(0), C("base").fill_null(False))
        )

        def scale(name):
            return C(name) / (C(name).max().over("rid") + 1e-10)

        cand = (
            cand.with_columns(
                s_adjust=(C("sess_knn") + C("sess_next") * 2 + C("sess_msg") * 3)
                / (C("uniq_users_14d") + 3).pow(0.40)
            )
            .with_columns(
                score=(
                    (0.8 * scale("s_adjust") + 0.2 * scale("sess_local"))
                    * (0.4 + C("sess_geo").sqrt())
                ).cast(pl.Float32)
            )
            .sort(["rid", "score", I], descending=[False, True, False])
            .with_columns(sess_rank=C(I).cum_count().over("rid"))
            .filter(C("base") | ((~C("base")).cum_sum().over("rid") <= 180))
            .select(*K, "score", *F, "sess_geo", "sess_local", "sess_rank", "base")
        )
        out.append(cand)
    result = pl.concat(out)
    assert result["base"].sum() == len(base)
    assert result["score"].is_finite().all()
    result.write_parquet(OUT / f"{split}.parquet")
    report(split, result, targets)


def report(split, data, targets):
    hits = data.join(targets, on=K)
    counts = targets.group_by(Q).len()
    ideal = np.cumsum([0] + [1 / np.log2(k + 2) for k in range(10)])
    hits = hits.join(counts, on=Q)
    rank = hits["sess_rank"].to_numpy()
    div = ideal[np.minimum(10, hits["len"].to_numpy())]
    ndcg = np.sum((rank <= 10) / np.log2(rank + 1) / div) / len(counts)
    metrics = {
        "base": int(hits["base"].sum()),
        "union": len(hits),
        "targets": len(targets),
        "ndcg": float(ndcg),
        "top10_extras": int(hits.filter((~C("base")) & (C("sess_rank") <= 10)).height),
        "recall100": float(
            np.sum((rank <= 100) / hits["len"].to_numpy()) / len(counts)
        ),
    }
    print(split, metrics, flush=True)
    (OUT / (split.replace(" ", "_") + ".json")).write_text(
        json.dumps(metrics, indent=2)
    )


def matrix(split):
    folder = (
        (CACHE / split) if split.startswith("dev") else ART / "train_splits" / split
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    data = pl.read_parquet(OUT / f"{split}.parquet")
    targets = pl.read_parquet(folder / "targets.parquet")
    rank = (
        pl.scan_parquet(ART / f"ltr_preds/setrank_v2/{split}.parquet")
        .join(data.select(Q).unique().lazy(), on=Q, how="semi")
        .select(*K, C("score").alias("net"))
        .collect()
    )
    features = [
        "uniq_users_14d",
        "views_24h",
        "msgs_24h",
        "favs_24h",
        "age_hours",
        "recency_hours",
        "msgs_14d",
        "favs_14d",
    ]
    stats = (
        pl.scan_parquet(
            ART / "cache" / manifest["signature"]["split"] / "item_stats.parquet"
        )
        .select(I, *features)
        .join(data.select(I).unique().lazy(), on=I, how="semi")
        .collect(engine="streaming")
    )
    hist = (
        pl.read_parquet(folder / "user_history.parquet")
        .join(
            pl.read_parquet(folder / "requests.parquet").join(
                data.select(Q), on=Q, how="semi"
            ),
            on=[U, *GROUP],
        )
        .group_by(*K)
        .agg(
            pl.len().alias("cnt"),
            (C("event_type") == "favorite").sum().alias("favs"),
            ((manifest["cutoff_us"] - C(TIME).max()) / 3.6e9)
            .cast(pl.Float32)
            .alias("gap"),
        )
    )
    data = (
        data.join(rank, on=K, how="left")
        .join(hist, on=K, how="left")
        .join(stats, on=I, how="left")
        .with_columns(
            delta=C("net") - C("net").max().over(Q),
            rate=C("sess_next") / (C("sess_knn") + 0.002),
            pop_corrected=C("sess_knn") / (C("uniq_users_14d") + 1),
            intent=C("sess_msg") / (C("sess_knn") + 0.002),
        )
        .join(targets.with_columns(y=pl.lit(1)), on=K, how="left")
        .with_columns(C("y").fill_null(0))
        .sort(K)
    )
    cols = [col for col in data.columns if col not in [*K, "y"]]
    return (
        data.select(*K, "y", "net"),
        data.select(C(cols).cast(pl.Float32)).to_numpy(),
        targets,
    )


def stack():
    import lightgbm as lgb

    train, X, _ = matrix("val_m9")
    # The historical validation slice precedes both dev cutoffs.
    booster = lgb.train(
        {
            "deterministic": True,
            "force_col_wise": True,
            "objective": "binary",
            "num_leaves": 12,
            "seed": 2027,
            "num_threads": 2,
            "learning_rate": 0.08,
            "min_data_in_leaf": 110,
            "lambda_l2": 2,
            "verbosity": -1,
        },
        lgb.Dataset(X, label=train["y"].to_numpy()),
        num_boost_round=90,
    )
    del train, X
    dest = OUT / "stack"
    dest.mkdir(exist_ok=True)
    booster.save_model(str(dest / "model.txt"))
    for split in ["dev1", "dev2"]:
        data, X, targets = matrix(split)
        logits = booster.predict(X, raw_score=True, num_threads=2)
        net = data["net"].fill_null(-7).to_numpy()
        for weight in [0, 0.35, 1]:
            scored = data.select(*K, "net").with_columns(
                score=pl.Series((1 - weight) * net + weight * logits)
            )
            if weight == 0:
                scored = scored.filter(C("net").is_not_null())
            ranked = scored.sort(
                [Q, "score", I], descending=[False, True, False]
            ).with_columns(
                sess_rank=C(I).cum_count().over(Q), base=C("net").is_not_null()
            )
            report(f"{split} {weight}", ranked, targets)
            if weight == 1:
                scored.select(*K, "score").write_parquet(dest / f"{split}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="*")
    parser.add_argument(
        "--stack",
        action="store_true",
        help="Train on val_m9 and evaluate both development splits.",
    )
    args = parser.parse_args()
    if not args.splits and not args.stack:
        parser.error("Specify splits (val_m9, dev1, dev2) or --stack")
    for name in args.splits:
        if name not in ("val_m9", "dev1", "dev2"):
            parser.error("Only val_m9, dev1 and dev2 supported")
        build(name)
    if args.stack:
        stack()
