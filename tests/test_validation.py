import math

import polars as pl
import pytest

from recsys import data, splits
from recsys.data import DAY, HOUR, MESSAGE, TIME, anchors
from recsys.metrics import evaluate, read_rankings


def test_reconstruction_and_boundaries(tmp_path, monkeypatch):
    """A future-only item and a future metadata update cannot enter the snapshot."""
    T = -4 * DAY
    events = [
        (1, 1, "view", T - 6 * HOUR, 5),
        (1, 2, "view", T, 5),
        (1, 3, "view", T, 5),
        (1, 4, MESSAGE, T, 5),
        (2, 5, "view", T - DAY, 5),
        (2, 6, "view", T - DAY, 5),
        (1, 2, MESSAGE, T + 1, 5),
        (1, 3, MESSAGE, T + DAY, 5),
        (1, 4, MESSAGE, T + 1, 5),
        (1, 5, MESSAGE, T + DAY + 1, 5),
        (1, 6, MESSAGE, T + 1, 9),
        (1, 7, MESSAGE, T + 1, 5),
    ]
    table = pl.DataFrame(
        events,
        schema=["user_id", "item_id", "event_type", TIME, "microcat_id"],
        orient="row",
    ).with_columns(region_id=pl.lit(0), location_id=pl.lit(1))
    path = tmp_path / "history.parquet"
    table.write_parquet(path)
    for module in [data, splits]:
        monkeypatch.setattr(module, "raw", lambda name: path)
        monkeypatch.setattr(module, "CACHE", tmp_path / "processed")
    monkeypatch.setitem(data.CFG, "user_sample_modulus", 1)
    splits.prepare("dev2")
    d = data.CACHE / "dev2"
    q = pl.read_parquet(d / "requests.parquet")
    assert q["anchor_item_id"].to_list() == [2]
    assert pl.read_parquet(d / "targets.parquet")["item_id"].sort().to_list() == [3, 6]
    assert set(pl.read_parquet(d / "catalog/*.parquet")["item_id"]) == set(range(1, 7))
    assert pl.read_parquet(d / "user_history.parquet")[TIME].max() == T
    assert (
        anchors(table.filter(pl.col(TIME) == T).filter(pl.col("event_type") == "view"))[
            "anchor_item_id"
        ].item()
        == 2
    )


@pytest.fixture
def dataset(tmp_path):
    def save(name, frame):
        frame.write_parquet(tmp_path / f"{name}.parquet")

    (tmp_path / "catalog").mkdir()
    save(
        "catalog/0",
        pl.DataFrame(
            {
                "item_id": [1, 2, 3, 4, 5, 6],
                "microcat_id": [8] * 5 + [9],
                "region_id": [0] * 6,
            }
        ),
    )
    save(
        "requests",
        pl.DataFrame(
            {
                "request_id": ["a", "b"],
                "user_id": [7, 7],
                "anchor_item_id": [1, 2],
                "microcat_id": [8, 8],
                "region_id": [0, 0],
            }
        ),
    )
    save("targets", pl.DataFrame({"request_id": ["a", "a"], "item_id": [2, 3]}))
    save("blocked", pl.DataFrame({"user_id": [7], "item_id": [5]}))
    return tmp_path


def prediction(a, b=()):
    return pl.DataFrame(
        {"request_id": ["a", "b"], "item_ids": [a, list(b)]},
        schema={"request_id": pl.String, "item_ids": pl.List(pl.Int32)},
    )


def test_score(dataset):
    score = evaluate(dataset, prediction([4, 2]))
    assert score["ndcg_at_10"] == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3)) / 2
    )
    assert score["recall_at_100"] == 0.25
    assert score["ndcg_positive"] == score["ndcg_at_10"] * 2
    assert score["coverage"] == 0.5


@pytest.mark.parametrize("ranked", [[1], [5], [6], [99], [2, 2], [None]])
def test_invalid_item(dataset, ranked):
    with pytest.raises(ValueError):
        evaluate(dataset, prediction(ranked))


def test_missing_request(dataset):
    with pytest.raises(ValueError):
        evaluate(dataset, prediction([]).head(1))


def test_csv(dataset):
    f = dataset / "rank.csv"
    f.write_text("request_id,item_ids\na,4 2\nb,\n")
    frame, lim = read_rankings(f)
    assert evaluate(dataset, frame, limit=lim)["recall_at_100"] == 0.25
    with pytest.raises(ValueError):
        evaluate(dataset, frame, limit=1)


def test_rank_cutoffs(dataset):
    catalog_file = dataset / "catalog/0.parquet"
    catalog = pl.read_parquet(catalog_file)
    extra = pl.DataFrame(
        {
            "item_id": list(range(10, 110)),
            "microcat_id": [8] * 100,
            "region_id": [0] * 100,
        }
    )
    pl.concat([catalog, extra]).write_parquet(catalog_file)
    ranked = [*range(10, 19), 2, *range(19, 108), 3]
    assert len(ranked) == 100
    score = evaluate(dataset, prediction(ranked))
    assert score["ndcg_positive"] == pytest.approx(
        1 / math.log2(11) / (1 + 1 / math.log2(3))
    )
    assert score["recall_positive"] == 1
    with pytest.raises(ValueError):
        evaluate(dataset, prediction(ranked + [108]))
