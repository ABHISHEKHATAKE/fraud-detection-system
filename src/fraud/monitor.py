"""Monitoring: feature drift (PSI), weekly performance decay, and a retraining simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import categorical_columns, numeric_columns
from .metrics import pr_auc, recall_at_fpr
from .model import FraudModel, model_params

DAY = 86400
# cumulative counters grow with account age by construction -> PSI would always alert
CUMULATIVE = {"card_n_prior", "device_n_cards_prior"}


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                   # (near-)constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    r = ref.astype(str).value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=1e-4)
    c = cur.astype(str).value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=1e-4)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, warn=0.10, alert=0.25) -> pd.DataFrame:
    rows = []
    for f in numeric_columns(ref):
        rows.append((f, psi_numeric(ref[f], cur[f])))
    for f in categorical_columns(ref):
        rows.append((f, psi_categorical(ref[f], cur[f])))
    t = pd.DataFrame(rows, columns=["feature", "psi"])
    t = t[~t.feature.isin(CUMULATIVE)].sort_values("psi", ascending=False)   # excluded: see CUMULATIVE
    t["status"] = np.where(t.psi >= alert, "ALERT", np.where(t.psi >= warn, "warn", "ok"))
    return t.reset_index(drop=True)


def score_drift(ref_scores, cur_scores) -> float:
    return psi_numeric(pd.Series(ref_scores), pd.Series(cur_scores))


def weekly_performance(df: pd.DataFrame, scores, thr_review, fpr_target=0.01) -> pd.DataFrame:
    d = df[["timestamp", "is_fraud"]].copy()
    d["score"] = scores
    d["week"] = ((d["timestamp"] - d["timestamp"].min()).dt.total_seconds() // (7 * DAY)).astype(int)
    rows = []
    for w, g in d.groupby("week"):
        if len(g) < 200 or g.is_fraud.sum() < 5:
            continue
        flagged = g.score >= thr_review
        rows.append({"week": int(w), "start": g.timestamp.min().date().isoformat(), "n": len(g),
                     "fraud_rate": g.is_fraud.mean(), "pr_auc": pr_auc(g.is_fraud, g.score),
                     f"recall@{int(fpr_target*100)}%FPR": recall_at_fpr(g.is_fraud, g.score, fpr_target),
                     "recall_at_policy": float(flagged[g.is_fraud == 1].mean())})
    return pd.DataFrame(rows)


def simulate_retraining(feats: pd.DataFrame, test: pd.DataFrame, static_model: FraudModel,
                        cfg: dict) -> pd.DataFrame:
    """Static model vs a model retrained before every chunk, respecting label delay.

    Real fraud labels (chargebacks) arrive days/weeks late, so a model retrained at time t can
    only use transactions older than t - label_delay.
    """
    mon, mcfg = cfg["monitoring"], cfg["model"]
    chunk, delay = mon["retrain_chunk_days"] * DAY, mon["label_delay_days"] * DAY
    t0, t1 = test["timestamp"].min(), test["timestamp"].max()
    params = model_params(mcfg)
    rows, start = [], t0
    while start < t1:
        end = start + pd.Timedelta(seconds=chunk)
        cur = test[(test.timestamp >= start) & (test.timestamp < end)]
        if len(cur) >= 200 and cur.is_fraud.sum() >= 5:
            past = feats[feats.timestamp < start - pd.Timedelta(seconds=delay)]
            rt = FraudModel(params, "none", False, static_model.backend, cfg["seed"], mcfg).fit(past)
            rows.append({"chunk_start": start.date().isoformat(), "n": len(cur),
                         "frauds": int(cur.is_fraud.sum()),
                         "static_pr_auc": pr_auc(cur.is_fraud, static_model.predict_proba(cur)),
                         "retrained_pr_auc": pr_auc(cur.is_fraud, rt.predict_proba(cur))})
        start = end
    return pd.DataFrame(rows)
