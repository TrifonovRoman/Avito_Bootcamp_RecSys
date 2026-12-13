"""Paired comparison on positive development requests. No dev-fitted parameters."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
import argparse
import json

import polars as pl
from growth_behavior import ART, OUT, C, I, K, Q, U, directory
from growth_compare import check, evaluate, interval

DEST = ART / "round2"
BRANCHES = ["expanded", "sequence", "funnel"]


def checked_join(x, y, name):
    if y["score"].null_count() or not y["score"].is_finite().all():
        raise ValueError(f"Invalid score in {name}")
    if len(y) != len(x) and len(y) != x["setrank_v2"].drop_nulls().len():
        raise ValueError(f"Incomplete scores: {name}")
    x = x.join(
        y.select(*K, C("score").cast(pl.Float64).alias(name)),
        on=K,
        how="left",
        validate="1:1",
    )
    if (
        x[name].drop_nulls().len() != len(y)
        or x.filter(C("setrank_v2").is_not_null() & C(name).is_null()).height
    ):
        raise ValueError(f"Key mismatch: {name}")
    return x


def fusion(x, cols):
    # Truncated reciprocal ranks downweight tail differences and allow missing scores.
    ordered = x.sort(K)
    ranks = [
        (1 / (8 + C(m).rank("ordinal", descending=True).over(Q))).fill_null(0)
        for m in cols
    ]
    return ordered.with_columns(fused=pl.mean_horizontal(ranks))


def compare(s, branches):
    x = pl.read_parquet(
        OUT / f"union/{s}.parquet", columns=K + ["setrank_v2", "mix", "stack"]
    )
    check(x, s)
    for m in branches:
        x = checked_join(x, pl.read_parquet(DEST / m / f"{s}.parquet"), m)
    x = fusion(x, ["setrank_v2", "mix", "stack", *branches])
    if {"expanded", "funnel"} <= set(branches):
        # Preserve SetRank order. An extra can enter at position k only when
        # both independent scorers place it at k or better.
        def position(m):
            return C(m).rank("ordinal", descending=True).over(Q).cast(pl.Float64)

        x = x.with_columns(
            rescue=pl.coalesce(
                -position("setrank_v2"),
                0.5 - pl.max_horizontal(position("expanded"), position("funnel")),
            )
        )
    x.write_parquet(DEST / f"{s}.parquet")
    targets = pl.read_parquet(directory(s) / "targets.parquet")
    results = {}
    for m in x.columns[2:]:
        ranked = x.filter(C(m).is_not_null())
        a = evaluate(ranked, s, m)
        if m == "setrank_v2":
            ref = a
        delta = a["ndcg"].to_numpy() - ref["ndcg"].to_numpy()
        top = (
            ranked.sort([Q, m, I], descending=[False, True, False]).group_by(Q).head(10)
        )
        hits = top.join(targets, on=K, how="semi")
        if len(hits) != a["hits"].sum():
            raise ValueError(m)
        results[m] = {
            "ndcg": a["ndcg"].mean(),
            "recall100": a["r100"].mean(),
            "hits10": len(hits),
            "extra_hits10": hits["setrank_v2"].null_count(),
            "extra_slots10": top["setrank_v2"].null_count(),
            "delta": delta.mean(),
            "ci": interval(delta, a[U].to_numpy()),
        }
        print(s, m, results[m])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("branches", nargs="*", default=BRANCHES)
    args = parser.parse_args()
    results = {s: compare(s, args.branches) for s in ("dev1", "dev2")}
    (DEST / "metrics.json").write_text(json.dumps(results, indent=2))
