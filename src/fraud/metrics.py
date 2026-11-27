"""Metrics that matter for fraud: accuracy is useless at ~2% prevalence."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def pr_auc(y, s):
    return float(average_precision_score(y, s)) if np.sum(y) > 0 else float("nan")


def roc_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def recall_at_fpr(y, s, fpr_target=0.01):
    """Best recall achievable while keeping false-positive rate <= target."""
    fpr, tpr, thr = roc_curve(y, s)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def threshold_at_fpr(y, s, fpr_target=0.01):
    fpr, tpr, thr = roc_curve(y, s)
    ok = np.where(fpr <= fpr_target)[0]
    return float(thr[ok[-1]]) if len(ok) else float(np.max(s) + 1e-9)


def precision_at_k(y, s, k_frac=0.01):
    k = max(1, int(len(y) * k_frac))
    top = np.argsort(-s, kind="stable")[:k]
    return float(np.mean(np.asarray(y)[top]))


def cost_at_threshold(y, s, amount, thr, review_cost=50.0, loss_mult=1.0):
    """Total business cost if every txn with score >= thr is reviewed/blocked.

    cost = review_cost * (#flagged) + loss_mult * (amount of frauds NOT flagged)
    """
    y, s, amount = np.asarray(y), np.asarray(s), np.asarray(amount)
    flagged = s >= thr
    missed = loss_mult * float(np.sum(amount[(y == 1) & ~flagged]))
    return float(review_cost * flagged.sum() + missed)


def baseline_cost(y, amount, loss_mult=1.0):
    """Cost of having no model at all: every fraud goes through."""
    return float(loss_mult * np.sum(np.asarray(amount)[np.asarray(y) == 1]))


def best_cost_threshold(y, s, amount, review_cost=50.0, loss_mult=1.0):
    """Exact cost-minimising threshold via one sort + cumulative sums."""
    y, s, amount = np.asarray(y), np.asarray(s), np.asarray(amount)
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    loss = loss_mult * amount[order] * y[order]
    caught = np.cumsum(loss)
    k = np.arange(1, len(s) + 1)
    cost = review_cost * k + (loss.sum() - caught)
    # only cut between distinct scores (ties must be flagged together)
    valid = np.r_[s_sorted[:-1] > s_sorted[1:], True]
    cost_valid = np.where(valid, cost, np.inf)
    best = int(np.argmin(cost_valid))
    if cost_valid[best] >= loss.sum():                      # flagging nothing is cheaper
        return float(s_sorted[0] + 1e-9), float(loss.sum())
    return float(s_sorted[best]), float(cost_valid[best])


def threshold_for_precision(y, s, min_precision=0.9, min_flagged=20):
    """Lowest threshold whose precision on this set is >= min_precision (for auto-block)."""
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    valid = np.r_[ss[:-1] > ss[1:], True] & (np.arange(1, len(ys) + 1) >= min_flagged)
    ok = np.where((prec >= min_precision) & valid)[0]
    return float(ss[ok[-1]]) if len(ok) else float(ss[0] + 1e-9)


def evaluate(y, s, amount, thr_review, cfg) -> dict:
    c, p = cfg["costs"], cfg["policy"]
    base = baseline_cost(y, amount, c["missed_fraud_multiplier"])
    cost = cost_at_threshold(y, s, amount, thr_review, c["review_cost"], c["missed_fraud_multiplier"])
    flagged = np.asarray(s) >= thr_review
    y = np.asarray(y)
    return {
        "pr_auc": pr_auc(y, s),
        "roc_auc": roc_auc(y, s),
        f"recall@{int(p['fpr_target'] * 100)}%FPR": recall_at_fpr(y, s, p["fpr_target"]),
        f"precision@top{int(p['precision_k_frac'] * 100)}%": precision_at_k(y, s, p["precision_k_frac"]),
        "review_rate": float(flagged.mean()),
        "recall_at_policy": float(flagged[y == 1].mean()) if y.sum() else float("nan"),
        "precision_at_policy": float(y[flagged].mean()) if flagged.any() else float("nan"),
        "cost_inr": cost,
        "baseline_cost_inr": base,
        "savings_inr": base - cost,
        "savings_pct": (base - cost) / base * 100 if base > 0 else float("nan"),
    }


def bootstrap_ci(y, s, fn=pr_auc, n_boot=200, seed=0, alpha=0.05):
    """Percentile bootstrap CI - tells you which model differences are real and which are noise."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() > 0:
            vals.append(fn(y[i], s[i]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
