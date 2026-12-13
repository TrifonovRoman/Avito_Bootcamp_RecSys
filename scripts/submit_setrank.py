"""Score official v2 features and validate the serialized Stepik submission."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import polars as pl
import torch

from recsys.data import GROUP, MESSAGE, PAIR, ROOT, TIME, fingerprint, raw
from recsys.ltr.neural_rerank import (
    SetRankTransformer,
    _pack_queries,
    predict_queries,
    transform_features,
)
from recsys.ltr.train_gbdt import _clip_age_features


def score():
    torch.set_num_threads(4)
    cfg = json.loads((ROOT / "configs/ltr_setrank_v2.json").read_text())
    folder = ROOT / "artifacts/models" / cfg["model_name"]
    scaler = np.load(folder / "scaler.npz")
    cols = scaler["feature_cols"].tolist()
    model = SetRankTransformer(len(cols), cfg["d_model"], cfg["nhead"], cfg["dropout"])
    model.load_state_dict(
        torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    )
    data = pl.read_parquet(ROOT / cfg["ltr_cache_dir"] / "official.parquet")
    if not data["request_id"].is_sorted():
        data = data.sort("request_id", maintain_order=True)
    sizes = data["request_id"].rle().struct.field("len").to_numpy()
    ends = np.cumsum(sizes)
    scores = []
    start = 0
    for i in range(0, len(ends), 1024):
        end = int(ends[min(i + 1024, len(ends)) - 1])
        part = data.slice(start, end - start)
        if cfg["clip_age_14d"]:
            part = _clip_age_features(part)
        x = transform_features(
            part.select(cols).to_numpy().astype(np.float32),
            scaler["mean"],
            scaler["std"],
        )
        queries, _ = _pack_queries(part["request_id"].to_numpy(), x, None)
        scores.append(predict_queries(model, queries, part.height))
        start = end
    values = np.concatenate(scores)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    ranked = data.select("request_id", "item_id").with_columns(score=pl.Series(values))
    ranked.write_parquet(ROOT / "artifacts/ltr_preds/setrank_v2/official.parquet")
    print("Candidates:", len(ranked))
    return (
        ranked.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .group_by("request_id")
        .agg(pl.col("item_id").head(10).alias("item_ids"))
    )


def validate(path: Path):
    if path.stat().st_size > 5_000_000:
        raise ValueError("File exceeds 5 MB")
    requests = pl.read_parquet(raw("requests"))
    pairs, short = [], []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows) != ["request_id", "item_ids"]:
            raise ValueError("Invalid header")
        for expected, (key, ids) in zip(requests["request_id"], rows, strict=True):
            items = list(map(int, ids.split()))
            if (
                key != expected
                or len(items) > 10
                or len(set(items)) != len(items)
                or ids != " ".join(map(str, items))
            ):
                raise ValueError("Invalid request or item list")
            pairs.extend((key, item) for item in items)
            if len(items) < 10:
                short.append(key)
    catalog = pl.read_parquet(raw("catalog")).select("item_id", *GROUP)
    req = requests.join(
        catalog, left_on="anchor_item_id", right_on="item_id", how="left"
    )
    if req.height != requests.height or req["request_id"].n_unique() != requests.height:
        raise ValueError("Request coverage error")
    rec = pl.DataFrame(
        pairs, schema={"request_id": pl.String, "item_id": pl.Int32}, orient="row"
    ).join(req, on="request_id")
    blocked = (
        pl.scan_parquet(raw("history"))
        .filter((pl.col(TIME) <= 0) & (pl.col("event_type") == MESSAGE))
        .select(PAIR)
        .unique()
        .collect(engine="streaming")
    )
    if (
        rec.filter(pl.col("item_id") == pl.col("anchor_item_id")).height
        or rec.join(blocked, on=PAIR, how="semi").height
        or rec.join(catalog, on=["item_id", *GROUP], how="anti").height
    ):
        raise ValueError("Ineligible recommendation")
    for key in short:
        row = req.filter(pl.col("request_id") == key)
        eligible = (
            row.join(catalog, on=GROUP)
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(blocked, on=PAIR, how="anti")
        )
        if eligible.height != rec.filter(pl.col("request_id") == key).height:
            raise ValueError("Avoidable short list")
    print(
        "Verified requests, items, short lists, bytes, SHA256:",
        len(req),
        len(rec),
        len(short),
        path.stat().st_size,
        fingerprint(path),
    )


def main():
    top = score()
    out = ROOT / "submissions/answer.csv"
    tmp = out.with_suffix(".tmp")
    (
        pl.read_parquet(raw("requests"))
        .select("request_id")
        .join(top, on="request_id", how="left", validate="1:1", maintain_order="left")
        .with_columns(
            pl.col("item_ids").list.eval(pl.element().cast(pl.String)).list.join(" ")
        )
        .write_csv(tmp)
    )
    validate(tmp)
    tmp.replace(out)


if __name__ == "__main__":
    main()
