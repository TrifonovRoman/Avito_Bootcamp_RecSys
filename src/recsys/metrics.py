"""Score arbitrary ordered retrieval lists. One row per request, including empty lists."""

import math
from collections import defaultdict

import polars as pl

from .data import GROUP


def evaluate(directory, predictions, *, limit=100):
    req = pl.read_parquet(directory / "requests.parquet")
    if set(predictions.columns) != {"request_id", "item_ids"}:
        raise ValueError("Expected request_id and item_ids")
    schema = predictions.schema
    if (
        schema["request_id"] != pl.String
        or not isinstance(schema["item_ids"], pl.List)
        or not schema["item_ids"].inner.is_integer()
    ):
        raise ValueError("Expected string request_id and list of integer item IDs")
    if (
        predictions["request_id"].n_unique() != req.height
        or predictions.height != req.height
        or req.join(predictions, on="request_id", how="anti").height
    ):
        raise ValueError("Duplicate, missing or unknown request")
    items = pl.col("item_ids")
    bad = predictions.filter(
        items.is_null()
        | (items.list.len() > limit)
        | (items.list.n_unique() != items.list.len())
        | items.list.eval(pl.element().is_null()).list.any()
    )
    if bad.height:
        raise ValueError("Null, duplicate item or list over depth limit")
    catalog = pl.scan_parquet(directory / "catalog/*.parquet").select("item_id", *GROUP)
    blocked = pl.scan_parquet(directory / "blocked.parquet")
    pairs = (
        predictions.lazy()
        .join(req.lazy(), on="request_id")
        .explode("item_ids", empty_as_null=False)
        .rename({"item_ids": "item_id"})
    )
    # Anti/semi checks cover even the tail positions used by Recall@100.
    invalid = (
        pairs.join(catalog, on=["item_id", *GROUP], how="anti")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )
    forbidden = (
        pairs.filter(pl.col("item_id") == pl.col("anchor_item_id"))
        .select(pl.len())
        .collect()
        .item()
        + pairs.join(blocked, on=["user_id", "item_id"], how="semi")
        .select(pl.len())
        .collect()
        .item()
    )
    if invalid or forbidden:
        raise ValueError(
            f"Ineligible catalog/group={invalid}, anchor/prior contact={forbidden}"
        )
    labels = defaultdict(set)
    for q, i in pl.read_parquet(directory / "targets.parquet").iter_rows():
        labels[q].add(i)
    gains = [1 / math.log2(n + 2) for n in range(10)]
    ndcg = recall = 0.0
    for q, ranked in predictions.iter_rows():
        relevant = labels.get(q)
        if relevant:
            dcg = sum(g for g, i in zip(gains, ranked) if i in relevant)
            ndcg += dcg / sum(gains[: len(relevant)])
            recall += len(relevant.intersection(ranked[:100])) / len(relevant)
    # Supply excludes all previously contacted group items and the anchor (count union once).
    size = catalog.group_by(GROUP).len().rename({"len": "supply"})
    bans = (
        blocked.join(catalog, on="item_id")
        .group_by("user_id", *GROUP)
        .len()
        .rename({"len": "bans"})
    )
    capacity = (
        req.lazy()
        .join(size, on=GROUP, how="left")
        .join(bans, on=["user_id", *GROUP], how="left")
        .join(
            blocked.rename({"item_id": "anchor_item_id"}).with_columns(
                contacted=pl.lit(1)
            ),
            on=["user_id", "anchor_item_id"],
            how="left",
        )
        .with_columns(
            available=pl.col("supply").fill_null(0).cast(pl.Int64)
            - pl.col("bans").fill_null(0)
            - 1
            + pl.col("contacted").fill_null(0)
        )
        .with_columns(pl.col("available").clip(lower_bound=0))
        .select("request_id", "available")
        .collect(engine="streaming")
    )
    lengths = predictions.select("request_id", items.list.len().alias("n")).join(
        capacity, on="request_id"
    )
    return {
        "requests": req.height,
        "positive_requests": len(labels),
        "ndcg_at_10": ndcg / req.height,
        "recall_at_100": recall / req.height,
        "ndcg_positive": ndcg / len(labels) if labels else None,
        "recall_positive": recall / len(labels) if labels else None,
        "coverage": lengths.select((pl.col("n") > 0).mean()).item(),
        "ten_returned": lengths.select((pl.col("n") >= 10).mean()).item(),
        "insufficient_supply": lengths.filter(pl.col("available") < 10).height,
        "avoidable_short_lists": lengths.filter(
            pl.col("n") < pl.min_horizontal("available", pl.lit(10))
        ).height,
    }


def read_rankings(path):
    if path.suffix.lower() != ".csv":
        return pl.read_parquet(path), 100
    frame = pl.read_csv(
        path, schema_overrides={"request_id": pl.String, "item_ids": pl.String}
    )
    frame = frame.with_columns(
        pl.col("item_ids")
        .fill_null("")
        .str.extract_all(r"\S+")
        .list.eval(pl.element().cast(pl.Int32))
    )
    return frame, 10
