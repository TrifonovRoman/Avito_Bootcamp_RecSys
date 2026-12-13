"""Measure retrieval complementarity and the cost of reserving a top-10 slot."""

import json

import polars as pl
from growth_behavior import OUT, C, I, K, Q, U, directory
from growth_compare import evaluate, interval


def audit(s):
    x = pl.read_parquet(OUT / f"union/{s}.parquet")
    t = pl.read_parquet(directory(s) / "targets.parquet")
    base = C("setrank_v2").is_not_null()
    ranked = x.sort([Q, "stack", I], descending=[False, True, False]).with_columns(
        pos=C(I).cum_count().over(Q), extra=(~base).cum_sum().over(Q)
    )
    hit = ranked.join(t, on=K, how="semi")
    new = hit.filter(~base)
    metrics = {
        "targets": len(t),
        "base_hits": hit.filter(base).height,
        "union_hits": len(hit),
        "session_only": new["full"].null_count(),
        "tower_only": new["sessions"].null_count(),
        "both": new.drop_nulls(["full", "sessions"]).height,
    }
    for k in (10, 100, 180):
        metrics[f"extra{k}"] = new.filter(C("pos") <= k).height
        metrics[f"total{k}"] = hit.filter(C("pos") <= k).height
    ref = evaluate(ranked, s, "stack")
    candidates = ranked.filter((~base) & (C("extra") == 1))
    metrics["first_extra_hits"] = candidates.join(t, on=K, how="semi").height
    metrics["extra_first_eligible"] = len(candidates)
    for k in (5, 10):
        forced = ranked.with_columns(
            forced=pl.when((~base) & (C("extra") == 1) & (C("pos") > k))
            .then(0.5 - k)
            .otherwise(-C("pos").cast(pl.Float64))
        )
        p = evaluate(forced, s, "forced")
        delta = (p["ndcg"] - ref["ndcg"]).to_numpy()
        metrics[f"forced{k}"] = [p["ndcg"].mean(), *interval(delta, p[U].to_numpy())]
    return metrics


if __name__ == "__main__":
    stats = {s: audit(s) for s in ("dev1", "dev2")}
    print(stats)
    (OUT / "union/audit.json").write_text(json.dumps(stats, indent=2))
