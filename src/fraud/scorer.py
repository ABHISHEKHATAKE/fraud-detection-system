"""Real-time scoring service logic (framework-agnostic; the API and dashboard both wrap this)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import joblib
import pandas as pd

from .features import FeatureStore

REASON_TEXT = {
    "amount": "Transaction amount is unusually high (INR {v:,.0f})",
    "log_amount": "Transaction amount is unusually high",
    "card_amt_ratio": "Amount is {v:.1f}x this card's usual spend",
    "card_amt_mean_prior": "Card's typical spend profile ({v:,.0f}) differs from this purchase",
    "card_txn_count_1h": "{v:.0f} transactions on this card in the last hour",
    "card_txn_count_24h": "{v:.0f} transactions on this card in the last 24h",
    "card_txn_count_7d": "{v:.0f} transactions on this card in the last 7 days",
    "card_amt_sum_24h": "INR {v:,.0f} spent on this card in the last 24h",
    "card_time_since_last": "Only {v:.0f}s since the previous transaction on this card",
    "card_n_prior": "Card has only {v:.0f} prior transactions",
    "is_new_device": "Device never seen before on this card",
    "is_new_country": "Country never seen before on this card",
    "device_n_cards_prior": "Device previously used by {v:.0f} other cards",
    "device_txn_count_1h": "{v:.0f} transactions from this device in the last hour",
    "device_txn_count_24h": "{v:.0f} transactions from this device in the last 24h",
    "hour": "Unusual time of day (hour {v:.0f})",
    "is_night": "Transaction at night",
    "dow": "Unusual day of week",
    "merchant_category": "High-risk merchant category: {v}",
    "channel": "Channel: {v}",
    "country": "Transaction country: {v}",
    "email_domain": "Email domain: {v}",
    "iforest_score": "Transaction pattern is statistically anomalous",
}


class Scorer:
    def __init__(self, artifacts_dir: str | Path = "artifacts", warm_start: bool = True):
        d = Path(artifacts_dir)
        self.model = joblib.load(d / "model.joblib")
        self.meta = json.loads((d / "meta.json").read_text())
        self.t_review = self.meta["thresholds"]["review"]
        self.t_block = self.meta["thresholds"]["block"]
        self.store = FeatureStore()
        hist = d / "history.joblib"
        if warm_start and hist.exists():                       # replay recent history -> warm velocity state
            h = joblib.load(hist)
            for r in h.to_dict("records"):
                self.store.update(r)

    def _complete(self, feats: dict, txn: dict) -> dict:
        """Fill dataset-specific extras (x_* numeric, cx_* categorical) from the request.

        Accepted either as txn["extras"] = {"C1": 3, "card6": "debit", ...} (original column names)
        or as top-level keys "x_C1" / "cx_card6". Missing -> NaN / "unknown" (the model handles both).
        """
        extras = txn.get("extras") or {}
        for c in getattr(self.model, "num_cols", []):
            if c not in feats:
                v = txn.get(c, extras.get(c[2:]))
                feats[c] = float("nan") if v is None else float(v)
        for c in getattr(self.model, "cat_cols", []):
            if c not in feats:
                v = txn.get(c, extras.get(c[3:]))
                bad = v is None or (isinstance(v, float) and math.isnan(v))
                feats[c] = "unknown" if bad else str(v)
        return feats

    def decide(self, score: float) -> str:
        return "block" if score >= self.t_block else "review" if score >= self.t_review else "approve"

    def _reasons(self, feats_row: pd.DataFrame, contrib_row: pd.Series, top_k: int = 3):
        out = []
        for name, c in contrib_row.sort_values(ascending=False).items():
            if c <= 0 or len(out) >= top_k:
                break
            if name == "iforest_score":
                v = None
            else:
                v = feats_row[name].iloc[0]
            tpl = REASON_TEXT.get(name, name.split("x_")[-1] + " = {v}")
            try:
                text = tpl.format(v=v)
            except (ValueError, TypeError):
                text = f"{name}={v}"
            out.append({"feature": name, "value": None if v is None else (v if isinstance(v, str) else float(v)),
                        "contribution": round(float(c), 4), "reason": text})
        return out

    def score(self, txn: dict, commit: bool = True, explain: bool = True) -> dict:
        t0 = time.perf_counter()
        feats = pd.DataFrame([self._complete(self.store.compute(txn), txn)])
        score = float(self.model.predict_proba(feats)[0])
        decision = self.decide(score)
        reasons = []
        if explain and decision != "approve":
            contrib, _ = self.model.contributions(feats)
            reasons = self._reasons(feats, contrib.iloc[0])
        if commit:
            self.store.update(txn)
        return {
            "transaction_id": txn.get("transaction_id"),
            "risk_score": round(score, 6),
            "decision": decision,
            "reasons": reasons,
            "features": {k: (None if (isinstance(v, float) and v != v) else v)
                         for k, v in feats.iloc[0].to_dict().items()},
            "model_version": self.meta.get("version"),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }
