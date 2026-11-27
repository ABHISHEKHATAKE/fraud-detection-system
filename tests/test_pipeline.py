import pandas as pd
import pytest

from fraud.scorer import Scorer


def test_training_produces_sane_artifacts(small_run):
    cfg, meta, art = small_run
    assert (art / "model.joblib").exists() and (art / "meta.json").exists()
    m = meta["test_metrics"]
    assert m["pr_auc"] > 0.3                     # far above the ~1% base rate
    assert meta["thresholds"]["block"] >= meta["thresholds"]["review"]
    assert m["savings_inr"] > 0                  # model must beat "no model" on cost


def test_scorer_flags_obvious_attack_and_passes_normal(small_run):
    cfg, meta, art = small_run
    s = Scorer(art, warm_start=False)
    t0 = pd.Timestamp("2024-04-01 02:00")
    attack = dict(card_id=1, device_id="DXNEW", country="NG", merchant_category="gift_cards",
                  channel="online", email_domain="tempmail.xyz", amount=9000.0)
    last = None
    for i in range(5):
        last = s.score({**attack, "timestamp": t0 + pd.Timedelta(minutes=5 * i)})
    assert last["decision"] in ("review", "block") and last["reasons"]
    normal = s.score(dict(card_id=2, device_id="T0001", country="IN", merchant_category="grocery",
                          channel="pos", email_domain="gmail.com", amount=500.0,
                          timestamp=pd.Timestamp("2024-04-01 13:00")), commit=False)
    assert normal["decision"] == "approve"


def test_commit_false_does_not_change_state(small_run):
    cfg, meta, art = small_run
    s = Scorer(art, warm_start=False)
    txn = dict(card_id=3, device_id="d", country="IN", merchant_category="fuel", channel="pos",
               email_domain="gmail.com", amount=800.0, timestamp=pd.Timestamp("2024-04-01 10:00"))
    s.score(txn, commit=False)
    assert s.store.card_ts[3] == []
    s.score(txn, commit=True)
    assert len(s.store.card_ts[3]) == 1


def test_api_roundtrip(small_run, monkeypatch):
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    cfg, meta, art = small_run
    monkeypatch.setenv("FRAUD_ARTIFACTS", str(art))
    from fraud.api import app
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        body = {"timestamp": "2024-04-01T02:00:00", "card_id": 1, "amount": 9000, "merchant_category": "gift_cards",
                "channel": "online", "country": "NG", "device_id": "DXAPI", "email_domain": "tempmail.xyz"}
        r = c.post("/score", json=body)
        assert r.status_code == 200 and r.json()["decision"] in {"approve", "review", "block"}
        assert c.post("/score", json={**body, "amount": -5}).status_code == 422     # validation
