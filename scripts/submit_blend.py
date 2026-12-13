"""Blend official SetRank v2 and LightGBM ExtraTrees scores for attempt 2."""

import json
import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import lightgbm as lgb
import numpy as np
import polars as pl
from submit_setrank import validate

from recsys.data import ROOT, raw

KEYS = ["request_id", "item_id"]
ART = ROOT / "artifacts"


def trees(split):
    folder = ART / "models/lgbm_extratrees"
    cols = json.loads((folder / "meta.json").read_text())["feature_cols"]
    model = lgb.Booster(model_file=str(folder / "model.txt"))
    data = pl.read_parquet(
        ART / f"ltr_cache/{split}.parquet",
        columns=KEYS + cols,
        n_rows=50000 if split == "dev2" else None,
    )
    scores = np.concatenate(
        [
            model.predict(
                part.select(cols).to_numpy().astype(np.float32), num_threads=4
            )
            for part in data.iter_slices(200000)
        ]
    ).astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Bad tree scores")
    return data.select(KEYS).with_columns(tree=pl.Series(scores))


def standardize(name):
    x = pl.col(name).cast(pl.Float64)
    return (x - x.mean().over("request_id")) / (
        x.std(ddof=0).over("request_id").fill_null(0) + 1e-8
    )


def main():
    sample = trees("dev2")
    check = sample.join(
        pl.read_parquet(ART / "ltr_preds/lgbm_extratrees/dev2.parquet"), on=KEYS
    )
    if len(check) != len(sample) or not np.allclose(
        check["tree"], check["score"], atol=1e-7
    ):
        raise ValueError("Historical replay failed")
    print("Historical replay OK", len(check))
    tree = trees("official")
    net = pl.read_parquet(ART / "ltr_preds/setrank_v2/official.parquet")
    both = net.join(tree, on=KEYS, validate="1:1")
    if not len(both) == len(tree) == len(net):
        raise ValueError("Candidate mismatch")
    both = both.with_columns(
        blend=0.35 * standardize("score") + 0.65 * standardize("tree")
    )
    if not both["blend"].is_finite().all():
        raise ValueError("Bad blend scores")
    both.write_parquet(ART / "blend02.parquet")
    top = (
        both.sort(["request_id", "blend", "item_id"], descending=[False, True, False])
        .group_by("request_id")
        .agg(pl.col("item_id").head(10).cast(pl.String).str.join(" ").alias("item_ids"))
    )
    out = ROOT / "submissions/02_setrank_extratrees/answer.csv"
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pl.read_parquet(raw("requests")).select("request_id").join(
        top, on="request_id", how="left", validate="1:1", maintain_order="left"
    ).write_csv(tmp)
    validate(tmp)
    tmp.replace(out)


if __name__ == "__main__":
    main()
