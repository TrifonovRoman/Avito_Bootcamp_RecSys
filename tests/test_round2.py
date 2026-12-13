"""Guard the compared candidate sets and dates without loading research caches."""

import importlib
from pathlib import Path

import polars as pl
import pytest


@pytest.fixture
def compare(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("r2_compare")


def test_key_alignment_and_pool_coverage(compare):
    x = pl.DataFrame(
        {"request_id": ["q"] * 3, "item_id": [5, 2, 1], "setrank_v2": [0.5, 0.4, None]}
    )
    y = pl.DataFrame({"request_id": ["q"] * 2, "item_id": [2, 5], "score": [0.1, 0.6]})
    joined = compare.checked_join(x, y, "other").sort("item_id")
    assert joined["other"].to_list() == [None, 0.1, 0.6]
    with pytest.raises(ValueError, match="Key mismatch"):
        compare.checked_join(x, y.with_columns(item_id=pl.Series([1, 2])), "bad")
    with pytest.raises(ValueError, match="Invalid score"):
        compare.checked_join(x, y.with_columns(score=float("nan")), "bad")


def test_fusion_ties_and_missing(compare):
    x = pl.DataFrame(
        {
            "request_id": ["q"] * 3,
            "item_id": [5, 2, 1],
            "a": [0.4, 0.4, None],
            "b": [0.5, 0.4, 0.6],
        }
    )
    fused = compare.fusion(x, ["a", "b"])
    assert fused["item_id"].to_list() == [1, 2, 5]
    assert fused["fused"].to_list() == pytest.approx(
        [1 / 18, (1 / 9 + 1 / 11) / 2, 1 / 10]
    )


def test_training_days_only(compare):
    for split in ["train_m10", "train_m11"]:
        assert compare.directory(split).parent.name == "train_splits"
    for split in ["official", "holdout", "train_m1"]:
        with pytest.raises(ValueError):
            compare.directory(split)


def test_softmax_uses_query_boundaries(compare):
    import numpy as np

    calibration = importlib.import_module("r2_calibrate")
    x = np.array([[1.0], [0.0], [1.0], [0.0], [1.0]])
    y = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
    sizes = np.array([2, 2, 1], dtype=np.uint32)
    w = calibration.learn(x, y, sizes)
    assert w.item() > 0
    x[:2] += 100
    np.testing.assert_allclose(calibration.learn(x, y, sizes), w, atol=1e-7)
