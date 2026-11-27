"""IEEE-CIS extras: loader mapping, V-column selection, and a small end-to-end run with extras."""
import copy

import numpy as np
import pandas as pd
import pytest

from fraud.data import load_ieee
from fraud.features import build_features, numeric_columns, categorical_columns
from fraud.scorer import Scorer
from fraud.train import load_config, run_training


def _fake_ieee(path, n=9000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.04).astype(int)
    dt = np.sort(rng.integers(86400, 86400 * 120, n))
    d = {"TransactionID": np.arange(n), "isFraud": y, "TransactionDT": dt,
         "TransactionAmt": rng.lognormal(4, 1, n), "ProductCD": rng.choice(list("WCHSR"), n),
         "card1": rng.integers(1000, 1300, n), "card2": rng.choice([np.nan, 111., 222.], n), "card3": 150., "card5": 226.,
         "card4": rng.choice(["visa", "mastercard", None], n), "card6": rng.choice(["debit", "credit"], n),
         "addr1": rng.choice([np.nan, 315., 204.], n), "addr2": rng.choice([np.nan, 87.], n),
         "P_emaildomain": rng.choice([None, "gmail.com", "yahoo.com"], n),
         "R_emaildomain": rng.choice([None, "gmail.com"], n)}
    for i in range(1, 15):
        d[f"C{i}"] = rng.poisson(2, n) + y * 3                         # informative
    for i in range(1, 16):
        d[f"D{i}"] = np.where(rng.random(n) < 0.3, np.nan, rng.exponential(30, n))
    for i in range(1, 10):
        d[f"M{i}"] = rng.choice(["T", "F", None], n) if i != 4 else rng.choice(["M0", "M1", "M2", None], n)
    base = rng.normal(size=n) + y
    for i in range(1, 80):                                              # V cols: groups of near-duplicates
        grp = base if i % 2 else rng.normal(size=n)
        d[f"V{i}"] = np.where(rng.random(n) < (0.7 if i > 70 else 0.1), np.nan, grp + rng.normal(0, 0.01, n))
    pd.DataFrame(d).to_csv(path / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": np.arange(0, n, 2), "DeviceInfo": rng.choice(["Win", "iOS", None], len(range(0, n, 2))),
                  "DeviceType": rng.choice(["desktop", "mobile"], len(range(0, n, 2)))}).to_csv(path / "train_identity.csv", index=False)


def test_loader_without_extras_is_unchanged(tmp_path):
    _fake_ieee(tmp_path)
    df = load_ieee(tmp_path)
    assert not [c for c in df.columns if c.startswith(("x_", "cx_"))]


def test_loader_extras_mapping_and_v_selection(tmp_path):
    _fake_ieee(tmp_path)
    df = load_ieee(tmp_path, {"enabled": True, "v_max": 10, "categorical": ["card4", "card6", "R_emaildomain"]})
    num = [c for c in df.columns if c.startswith("x_")]
    assert {"x_C1", "x_D15", "x_M1"} <= set(num) and "cx_M4" in df.columns     # M4 is categorical
    assert set(df["x_M1"].dropna().unique()) <= {0.0, 1.0}
    v = [c for c in num if c.startswith("x_V")]
    assert 0 < len(v) <= 10
    assert not any(c in v for c in ["x_V71", "x_V75"])                          # >50% missing columns are dropped
    corr = df[v].corr().abs().to_numpy().copy(); np.fill_diagonal(corr, 0)
    assert np.nanmax(corr) < 0.95                                               # near-duplicates removed
    assert df["x_C1"].dtype == np.float32
    assert {"cx_card4", "cx_card6", "cx_R_emaildomain"} <= set(df.columns)


def test_extras_flow_through_features_model_and_scorer(tmp_path):
    _fake_ieee(tmp_path)
    cfg = copy.deepcopy(load_config("configs/config.yaml"))
    cfg["data"].update(source="ieee", ieee_dir=str(tmp_path),
                       ieee_extra={"enabled": True, "v_max": 8, "categorical": ["card6"]})
    cfg["model"].update(n_estimators=30)
    cfg["paths"].update(artifacts=str(tmp_path / "art"), reports=str(tmp_path / "rep"))
    meta = run_training(cfg, quiet_plots=True)
    import joblib
    model = joblib.load(tmp_path / "art" / "model.joblib")
    assert any(c.startswith("x_C") for c in model.num_cols) and "cx_card6" in model.cat_cols
    assert meta["test_metrics"]["pr_auc"] > 0.1
    s = Scorer(tmp_path / "art", warm_start=False)
    txn = dict(card_id="a", timestamp=pd.Timestamp("2018-03-01 12:00"), amount=50.0, merchant_category="W", channel="mobile",
               country="87.0", device_id=None, email_domain="gmail.com", extras={"C1": 12, "D1": 3.0, "card6": "debit"})
    out = s.score(txn, commit=False)
    assert 0 <= out["risk_score"] <= 1
    assert out["features"]["x_C1"] == 12.0                                       # extras reach the model
    s.score({k: v for k, v in txn.items() if k != "extras"}, commit=False)       # missing extras -> NaN, no crash
