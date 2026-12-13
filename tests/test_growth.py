"""Regression tests for the positive-request experiment protocol."""

import importlib
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest


@pytest.fixture
def growth(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("growth_compare")


def test_ranking_keeps_missing_targets_and_item_ties(tmp_path, monkeypatch, growth):
    q, i = growth.K
    pl.DataFrame({q: ["a", "a", "b"], i: [2, 3, 4]}).write_parquet(
        tmp_path / "targets.parquet"
    )
    monkeypatch.setattr(growth, "directory", lambda s: tmp_path)
    monkeypatch.setattr(
        growth, "requests", lambda s: pl.DataFrame({q: ["a", "b"], "user_id": [1, 1]})
    )
    x = pl.DataFrame({q: ["a", "a"], i: [2, 1], "score": [1.0, 1.0]})
    perf = growth.evaluate(x, "dev1", "score")
    assert perf["ndcg"].to_list() == pytest.approx([1 / (1 + math.log2(3)), 0])
    assert perf["r100"].to_list() == [0.5, 0.0]
    assert perf["pool"].to_list() == [0.5, 0.0]
    with pytest.raises(ValueError):
        growth.evaluate(x.with_columns(score=float("nan")), "dev1", "score")


def test_bootstrap_resamples_buyers(growth):
    assert growth.interval(np.array([1.0, -1.0]), np.array([3, 3])) == [0.0, 0.0]
    assert growth.interval(np.array([1.0, -1.0]), np.array([3, 4])) == [-1.0, 1.0]


def test_session_break_future_and_self(tmp_path, growth):
    sessions = importlib.import_module("growth_sessions")
    path = tmp_path / "events.parquet"
    pl.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 2, 3, 3],
            "item_id": [1, 2, 1, 3, 4, 1, 5],
            "microcat_id": [7] * 7,
            "region_id": [9] * 7,
            "kind": [1, 3, 1, 3, 3, 1, 3],
            "t": [-10, -1, -10, -5, 1, -2000, -1],
        }
    ).write_parquet(path)
    seeds = pl.DataFrame({"rid": [0], "owner": [1], "item_id": [1], "w": [1.0]})
    matches = sessions.lookup(path, seeds, 0)
    assert set(matches["item_id"]) == {1, 3}
    assert matches.filter(pl.col("item_id") == 3)["sess_msg"].item() > 0


def test_no_holdout(growth):
    with pytest.raises(ValueError):
        growth.directory("holdout")
