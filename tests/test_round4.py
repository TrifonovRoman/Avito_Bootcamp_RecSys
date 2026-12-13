"""Unit tests for Round 4 chronological source guards and prior adjustment."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def r4_pool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("r4_build_pool")


@pytest.fixture
def r4_funnels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("r4_train_funnels_multi")


def test_chronological_sources_disjoint_and_guarded(r4_pool):
    m13 = r4_pool.source_paths("train_m13")[0]
    m12 = r4_pool.source_paths("train_m12")[0]
    m11 = r4_pool.source_paths("train_m11")[0]
    val = r4_pool.source_paths("val_m9")[0]
    assert len({m13, m12, m11, val}) == 4
    for forbidden in ("holdout", "official", "train_m7", "train_m14"):
        with pytest.raises(ValueError):
            r4_pool.source_paths(forbidden)
        with pytest.raises(ValueError):
            r4_pool.split_dir(forbidden)


def test_adjust_prior_exact_log_odds_shift(r4_funnels):
    # If true p = 0.01 and negatives are subsampled 10x, sampled odds = 10 * (0.01 / 0.99)
    true_p = np.array([0.001, 0.01, 0.1, 0.5], dtype=np.float64)
    factor = 10.0
    sampled_odds = factor * (true_p / (1.0 - true_p))
    sampled_p = sampled_odds / (1.0 + sampled_odds)
    recovered = r4_funnels.adjust_prior(sampled_p, factor)
    np.testing.assert_allclose(recovered, true_p, rtol=1e-5, atol=1e-6)


def test_final_pipeline_scripts_exist(monkeypatch):
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    pipe = importlib.import_module("run_final_pipeline")
    for _, step_args in pipe.TRAIN_STEPS + pipe.INFER_STEPS:
        assert (scripts_dir / step_args[0]).is_file(), f"Missing pipeline script: {step_args[0]}"
