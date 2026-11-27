import numpy as np
import pandas as pd

from fraud.data import generate_synthetic
from fraud.features import FeatureStore, NUMERIC_FEATURES, build_features


def _txn(ts, card=1, amount=100.0, device="d1", country="IN"):
    return dict(timestamp=pd.Timestamp(ts), card_id=card, amount=amount, device_id=device, country=country,
                merchant_category="grocery", channel="online", email_domain="gmail.com")


def test_velocity_windows_are_strictly_prior():
    s = FeatureStore()
    for ts in ["2024-01-01 10:00", "2024-01-01 10:30", "2024-01-01 11:00"]:
        s.update(_txn(ts))
    f = s.compute(_txn("2024-01-01 11:10", amount=50))
    assert f["card_txn_count_1h"] == 2          # 10:30 and 11:00 (10:00 is > 1h old)
    assert f["card_txn_count_24h"] == 3
    assert f["card_amt_sum_24h"] == 300
    assert f["card_time_since_last"] == 600
    assert f["card_amt_ratio"] == 0.5
    # compute() must NOT mutate state
    assert s.compute(_txn("2024-01-01 11:10", amount=50))["card_txn_count_1h"] == 2


def test_first_transaction_has_no_history_flags():
    f = FeatureStore().compute(_txn("2024-01-01 10:00"))
    assert f["is_new_device"] == 0 and f["is_new_country"] == 0
    assert np.isnan(f["card_time_since_last"]) and f["card_n_prior"] == 0


def test_new_device_country_and_device_sharing():
    s = FeatureStore()
    s.update(_txn("2024-01-01 10:00", card=1, device="a", country="IN"))
    s.update(_txn("2024-01-01 10:05", card=2, device="shared", country="IN"))
    s.update(_txn("2024-01-01 10:06", card=3, device="shared", country="IN"))
    f = s.compute(_txn("2024-01-01 11:00", card=1, device="shared", country="NG"))
    assert f["is_new_device"] == 1 and f["is_new_country"] == 1
    assert f["device_n_cards_prior"] == 2 and f["device_txn_count_1h"] == 2


def test_batch_equals_online_no_train_serve_skew():
    df = generate_synthetic(150, 40, seed=1).head(4000)
    batch = build_features(df)
    store, rows = FeatureStore(), []
    for r in df.sort_values(["timestamp", "transaction_id"]).to_dict("records"):
        rows.append(store.compute(r)); store.update(r)
    online = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(batch[NUMERIC_FEATURES].reset_index(drop=True), online[NUMERIC_FEATURES],
                                  check_dtype=False)


def test_no_lookahead_features_unchanged_when_future_removed():
    df = generate_synthetic(150, 40, seed=2).head(3000)
    full = build_features(df)
    cut = build_features(df.head(1500))
    pd.testing.assert_frame_equal(full[NUMERIC_FEATURES].head(1500).reset_index(drop=True),
                                  cut[NUMERIC_FEATURES], check_dtype=False)
