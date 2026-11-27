"""Chronological splitting. Fraud patterns drift, so we train on the past and test on the future."""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_split(feats: pd.DataFrame, train_frac: float = 0.6, valid_frac: float = 0.2):
    """Return (train, valid, test) with train < valid < test strictly in time."""
    feats = feats.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(feats)
    i, j = int(n * train_frac), int(n * (train_frac + valid_frac))
    tr, va, te = feats.iloc[:i], feats.iloc[i:j], feats.iloc[j:]
    assert tr["timestamp"].max() <= va["timestamp"].min() <= va["timestamp"].max() <= te["timestamp"].min()
    return tr.copy(), va.copy(), te.copy()


def random_split(feats: pd.DataFrame, test_frac: float = 0.2, seed: int = 0):
    """ANTI-PATTERN kept only to quantify how much a random split inflates results."""
    rng = np.random.default_rng(seed)
    mask = rng.random(len(feats)) < test_frac
    return feats[~mask].copy(), feats[mask].copy()
