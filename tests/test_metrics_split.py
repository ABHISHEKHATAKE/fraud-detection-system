import numpy as np
import pytest

from fraud.metrics import (best_cost_threshold, cost_at_threshold, precision_at_k, recall_at_fpr,
                           threshold_for_precision)
from fraud.monitor import psi_numeric
from fraud.split import time_split
from fraud.data import generate_synthetic
from fraud.features import build_features


def test_best_cost_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    s = np.clip(0.3 * y + rng.random(2000) * 0.7, 0, 1)
    amt = rng.lognormal(7, 1, 2000)
    thr, cost = best_cost_threshold(y, s, amt, review_cost=50)
    brute = min(cost_at_threshold(y, s, amt, t, 50) for t in np.unique(s))
    assert cost == pytest.approx(brute)
    assert cost_at_threshold(y, s, amt, thr, 50) == pytest.approx(cost)


def test_recall_and_precision_at_k():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .1])
    assert precision_at_k(y, s, 0.2) == 0.5
    assert recall_at_fpr(y, s, 0.2) == 1.0


def test_block_threshold_hits_precision_target():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.1).astype(int)
    s = np.clip(0.6 * y + rng.random(5000) * 0.5, 0, 1)
    t = threshold_for_precision(y, s, 0.9)
    flagged = s >= t
    assert y[flagged].mean() >= 0.9


def test_time_split_is_chronological_and_disjoint():
    f = build_features(generate_synthetic(100, 40, seed=3).head(3000))
    tr, va, te = time_split(f, 0.6, 0.2)
    assert tr.timestamp.max() <= va.timestamp.min() and va.timestamp.max() <= te.timestamp.min()
    assert len(tr) + len(va) + len(te) == len(f)


def test_psi_zero_for_identical_and_large_for_shift():
    import pandas as pd
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi_numeric(x, x) == pytest.approx(0, abs=1e-6)
    assert psi_numeric(x, x + 2) > 0.25
