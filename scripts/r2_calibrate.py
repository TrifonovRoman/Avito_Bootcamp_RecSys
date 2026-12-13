"""Estimate listwise score weights on day -9 only, then rerank SetRank's top 30."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import json

import numpy as np
import polars as pl
from growth_behavior import OUT, C, I, K, Q, U, directory, requests
from growth_compare import evaluate, interval, scorefile
from r2_compare import DEST
from scipy.optimize import minimize


def assemble(s, branches):
    a = scorefile(s, "setrank_v2").join(requests(s).select(Q), on=Q, how="semi")
    a = a.sort([Q, "setrank_v2", I], descending=[False, True, False]).with_columns(
        pos=C(I).cum_count().over(Q)
    )
    top = a.filter(C("pos") <= 30)
    for m in branches:
        if m in ("sequence", "funnel"):
            f = pl.read_parquet(
                DEST / m / f"{s}.parquet", columns=K + ["score"]
            ).rename({"score": m})
        else:
            f = scorefile(s, m)
        if m in ("lgbm_binary_v2", "funnel"):
            f = f.with_columns(C(m).clip(1e-9, 1).log())
        top = top.join(f, on=K, how="left", validate="1:1")
        if top[m].null_count() or not top[m].is_finite().all():
            raise ValueError(m)
    seen = pl.read_parquet(OUT / f"behavior/{s}.parquet", columns=K + ["seen"])
    top = top.join(seen, on=K, validate="1:1").sort(K)
    cols = ["setrank_v2"] + branches
    x = top.select(
        [
            ((C(m) - C(m).mean().over(Q)) / (C(m).std(ddof=0).over(Q) + 1e-5))
            for m in cols
        ]
    ).to_numpy()
    z = top["seen"].to_numpy()[:, None]
    return top, np.ascontiguousarray(np.column_stack([x, z, x * z]), dtype=float), a


def learn(x, y, sizes):
    """Grouped log-softmax. Weight by inverse ideal DCG, including missing targets."""
    sizes = np.asarray(sizes, dtype=np.int64)
    start = np.r_[0, np.cumsum(sizes)[:-1]]

    def obj(w):
        scores = x @ w
        scores -= np.repeat(np.maximum.reduceat(scores, start), sizes)
        exp = np.exp(scores)
        sums = np.add.reduceat(exp, start)
        mass = np.add.reduceat(y, start)
        loss = mass @ np.log(sums) - y @ scores + 15 * (w @ w)
        grad = x.T @ (exp * np.repeat(mass / sums, sizes) - y) + 30 * w
        return loss, grad

    fit = minimize(obj, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def run():
    dest = DEST / "calibrated"
    dest.mkdir(parents=True, exist_ok=True)
    branches = ["lgbm_extratrees", "lgbm_binary_v2", "experts", "sequence", "funnel"]
    top, x, _ = assemble("val_m9", branches)
    t = pl.read_parquet(directory("val_m9") / "targets.parquet")
    ideal = np.cumsum([0] + [1 / np.log2(k + 2) for k in range(10)])
    t = t.with_columns(
        y=pl.Series(
            1 / ideal[t.select(pl.len().over(Q)).to_series().to_numpy().clip(max=10)]
        )
    )
    y = (
        top.select(K)
        .join(t, on=K, how="left", maintain_order="left")["y"]
        .fill_null(0)
        .to_numpy()
    )
    sizes = top[Q].rle().struct.field("len").to_numpy()
    idx = [0, 1, 2, 3, 6, 7, 8, 9, 10]
    weights = learn(x, y, sizes)
    control = learn(x[:, idx], y, sizes)
    stats = {
        "inputs": ["setrank_v2"] + branches,
        "weights": weights.tolist(),
        "control": control.tolist(),
    }
    for s in ("dev1", "dev2"):
        top, x, a = assemble(s, branches)
        # Preserve the baseline tail, so Recall@100 is fixed by construction.
        p = top.select(K).with_columns(
            score=pl.Series(x @ weights), control=pl.Series(x[:, idx] @ control)
        )
        a = a.join(p, on=K, how="left").with_columns(
            C("score", "control").fill_null(-1e5 - C("pos").cast(pl.Float64))
        )
        a.write_parquet(dest / f"{s}.parquet")
        ref = evaluate(a, s, "setrank_v2")
        stats[s] = {}
        for m in ("control", "score"):
            perf = evaluate(a, s, m)
            delta = (perf["ndcg"] - ref["ndcg"]).to_numpy()
            stats[s][m] = [perf["ndcg"].mean(), *interval(delta, perf[U].to_numpy())]
        print(s, stats[s])
    (dest / "metrics.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run()
