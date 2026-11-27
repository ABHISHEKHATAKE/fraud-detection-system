"""Feature engineering - ONE code path for training and serving.

The classic production failure is *train/serve skew*: features computed one way in a
notebook (pandas rolling) and another way in the API. Here the batch pipeline simply
*replays* transactions through the same ``FeatureStore`` the API uses online, so the two
are identical by construction (and ``tests/test_features.py`` proves it).

All stateful features use **strictly prior** information (no look-ahead):
    * velocity      : txn count / amount sum per card in the last 1h, 24h, 7d
    * recency       : seconds since the card's previous transaction
    * behaviour     : amount vs the card's historical mean, new device, new country
    * graph-style   : number of *distinct other cards* previously seen on the same device
                      (device-sharing rings) and device velocity
"""
from __future__ import annotations

import math
from bisect import bisect_right, insort
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

H1, H24, D7 = 3600, 86400, 7 * 86400

NUMERIC_FEATURES = [
    "amount", "log_amount", "hour", "dow", "is_night",
    "card_txn_count_1h", "card_txn_count_24h", "card_txn_count_7d", "card_amt_sum_24h",
    "card_time_since_last", "card_n_prior", "card_amt_mean_prior", "card_amt_ratio",
    "is_new_device", "is_new_country",
    "device_n_cards_prior", "device_txn_count_1h", "device_txn_count_24h",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel", "country", "email_domain"]
# Optional dataset-specific columns (e.g. IEEE-CIS C/D/M/V): numeric start with "x_", categorical with "cx_".
# They are passed through untouched and picked up automatically by the model.
EXTRA_NUM_PREFIX, EXTRA_CAT_PREFIX = "x_", "cx_"


def numeric_columns(df) -> list:
    return NUMERIC_FEATURES + sorted(c for c in df.columns if c.startswith(EXTRA_NUM_PREFIX))


def categorical_columns(df) -> list:
    return CATEGORICAL_FEATURES + sorted(c for c in df.columns if c.startswith(EXTRA_CAT_PREFIX))


RAW_COLUMNS = ["card_id", "amount", "device_id", "country", "merchant_category",
               "channel", "email_domain"]


def to_epoch(ts) -> float:
    if isinstance(ts, (int, float, np.integer, np.floating)):
        return float(ts)
    if isinstance(ts, str):
        ts = pd.Timestamp(ts)
    if isinstance(ts, (pd.Timestamp, datetime)):
        return pd.Timestamp(ts).timestamp()      # naive timestamps are treated as UTC
    return float(ts)


def _valid(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and x != ""


class FeatureStore:
    """In-memory online store. In production swap the dicts for Redis / Feast / DynamoDB."""

    def __init__(self):
        self.card_ts = defaultdict(list)
        self.card_cum = defaultdict(lambda: [0.0])       # prefix sums of amount
        self.card_devices = defaultdict(set)
        self.card_countries = defaultdict(set)
        self.device_cards = defaultdict(set)
        self.device_ts = defaultdict(list)

    # ------------------------------------------------------------------ read
    def compute(self, txn: dict) -> dict:
        t = to_epoch(txn["timestamp"])
        card, amount = txn["card_id"], float(txn["amount"])
        dev, country = txn.get("device_id"), txn.get("country")

        ts, cum = self.card_ts[card], self.card_cum[card]
        n = bisect_right(ts, t)                                   # prior events only
        def window(w):
            i = bisect_right(ts, t - w)
            return n - i, cum[n] - cum[i]
        c1, _ = window(H1)
        c24, s24 = window(H24)
        c7, _ = window(D7)
        mean_prior = cum[n] / n if n else np.nan

        hour = int((t % 86400) // 3600)
        feats = {
            "amount": amount,
            "log_amount": math.log1p(max(amount, 0.0)),
            "hour": hour,
            "dow": int(((t // 86400) + 3) % 7),
            "is_night": int(hour < 6),
            "card_txn_count_1h": c1, "card_txn_count_24h": c24, "card_txn_count_7d": c7,
            "card_amt_sum_24h": s24,
            "card_time_since_last": max(t - ts[n - 1], 0.0) if n else np.nan,
            "card_n_prior": n,
            "card_amt_mean_prior": mean_prior,
            "card_amt_ratio": amount / mean_prior if n and mean_prior > 0 else np.nan,
            "is_new_device": int(n > 0 and _valid(dev) and dev not in self.card_devices[card]),
            "is_new_country": int(n > 0 and _valid(country) and country not in self.card_countries[card]),
            "device_n_cards_prior": 0, "device_txn_count_1h": 0, "device_txn_count_24h": 0,
        }
        if _valid(dev):
            cards = self.device_cards[dev]
            feats["device_n_cards_prior"] = len(cards) - (1 if card in cards else 0)
            dts = self.device_ts[dev]
            dn = bisect_right(dts, t)
            feats["device_txn_count_1h"] = dn - bisect_right(dts, t - H1)
            feats["device_txn_count_24h"] = dn - bisect_right(dts, t - H24)
        for c in CATEGORICAL_FEATURES:
            v = txn.get(c)
            feats[c] = v if _valid(v) else "unknown"
        return feats

    # ----------------------------------------------------------------- write
    def update(self, txn: dict) -> None:
        t = to_epoch(txn["timestamp"])
        card, amount = txn["card_id"], float(txn["amount"])
        ts = self.card_ts[card]
        if not ts or t >= ts[-1]:                                  # fast path: in-order arrival
            ts.append(t)
            self.card_cum[card].append(self.card_cum[card][-1] + amount)
        else:                                                      # late event: rebuild prefix sums
            amts = np.diff(self.card_cum[card]).tolist()
            pairs = list(zip(ts, amts))
            pairs.append((t, amount))
            pairs.sort()
            self.card_ts[card] = [p[0] for p in pairs]
            self.card_cum[card] = [0.0] + list(np.cumsum([p[1] for p in pairs]))
        dev, country = txn.get("device_id"), txn.get("country")
        if _valid(dev):
            self.card_devices[card].add(dev)
            self.device_cards[dev].add(card)
            insort(self.device_ts[dev], t)
        if _valid(country):
            self.card_countries[card].add(country)


def build_features(df: pd.DataFrame, store: FeatureStore | None = None,
                   return_store: bool = False):
    """Replay `df` chronologically through the store -> leak-free feature table."""
    df = df.sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)
    store = store or FeatureStore()
    cols = {c: df[c].tolist() for c in RAW_COLUMNS}
    ts = df["timestamp"].tolist()
    rows = []
    for i in range(len(df)):
        txn = {c: cols[c][i] for c in RAW_COLUMNS}
        txn["timestamp"] = ts[i]
        rows.append(store.compute(txn))
        store.update(txn)
    feats = pd.DataFrame(rows)
    meta = df[[c for c in ["transaction_id", "timestamp", "card_id", "is_fraud"] if c in df.columns]]
    extra_cols = [c for c in df.columns if c.startswith((EXTRA_NUM_PREFIX, EXTRA_CAT_PREFIX))]
    out = pd.concat([meta, feats, df[extra_cols]], axis=1)
    return (out, store) if return_store else out
