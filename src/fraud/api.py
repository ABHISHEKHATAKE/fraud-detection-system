"""FastAPI scoring service.

    uvicorn fraud.api:app --host 0.0.0.0 --port 8000
    curl -X POST localhost:8000/score -H 'content-type: application/json' -d @examples/txn.json

State note: the online FeatureStore lives in process memory, so run ONE worker (or move the store
to Redis/Feast to scale horizontally - see README "Productionising").
"""
from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, Union

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .scorer import Scorer

_state: dict = {}
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["scorer"] = Scorer(os.getenv("FRAUD_ARTIFACTS", "artifacts"))
    yield
    _state.clear()


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan,
              description="Real-time transaction risk scoring with explainable reason codes.")


class Transaction(BaseModel):
    transaction_id: Optional[Union[int, str]] = None
    timestamp: datetime
    card_id: Union[int, str]
    amount: float = Field(gt=0)
    merchant_category: str
    channel: str = "online"
    country: str = "IN"
    device_id: Optional[str] = None
    email_domain: Optional[str] = None
    extras: Optional[dict[str, Optional[Union[float, str]]]] = Field(
        default=None, description="Dataset-specific columns by original name, e.g. {'C1': 2, 'D1': 14, 'card6': 'debit'}")

    model_config = {"json_schema_extra": {"example": {
        "transaction_id": 1001, "timestamp": "2024-05-29T02:14:00", "card_id": 5, "amount": 9500.0,
        "merchant_category": "gift_cards", "channel": "online", "country": "NG",
        "device_id": "DXNEW1", "email_domain": "tempmail.xyz"}}}


class Reason(BaseModel):
    feature: str
    value: Optional[Union[float, str]] = None
    contribution: float
    reason: str


class ScoreResponse(BaseModel):
    transaction_id: Optional[Union[int, str]] = None
    risk_score: float
    decision: str = Field(description="approve | review | block")
    reasons: list[Reason]
    model_version: Optional[str] = None
    latency_ms: float


def _score(txn: Transaction, commit: bool) -> dict:
    d = txn.model_dump()
    with _lock:                                   # FeatureStore is not thread-safe
        out = _state["scorer"].score(d, commit=commit)
    out.pop("features", None)
    return out


@app.get("/health")
def health():
    return {"status": "ok", "model_version": _state["scorer"].meta.get("version")}


@app.get("/model-info")
def model_info():
    m = _state["scorer"].meta
    return {k: m[k] for k in ("version", "selected_experiment", "backend", "thresholds", "test_metrics", "trained_on")}


@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction, commit: bool = Query(True, description="Update velocity state with this txn")):
    return _score(txn, commit)


@app.post("/score/batch", response_model=list[ScoreResponse])
def score_batch(txns: list[Transaction], commit: bool = True):
    if len(txns) > 500:
        raise HTTPException(413, "max 500 transactions per batch")
    txns = sorted(txns, key=lambda t: t.timestamp)
    return [_score(t, commit) for t in txns]
