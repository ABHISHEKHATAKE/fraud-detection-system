"""Matplotlib figures saved to reports/."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pr_curves(curves: dict, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for name, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=name, lw=2)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-Recall (time-based TEST set)")
    ax.legend(); _save(fig, path)


def cost_curve(y, s, amount, cfg, thr, path):
    from .metrics import cost_at_threshold, baseline_cost
    c = cfg["costs"]
    grid = np.unique(np.quantile(s, np.linspace(0.5, 0.9995, 300)))
    costs = [cost_at_threshold(y, s, amount, t, c["review_cost"], c["missed_fraud_multiplier"]) for t in grid]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(grid, np.array(costs) / 1e5, lw=2, label="Total cost")
    ax.axhline(baseline_cost(y, amount, c["missed_fraud_multiplier"]) / 1e5, ls="--", c="gray", label="No model")
    ax.axvline(thr, c="crimson", ls=":", label=f"Chosen review threshold = {thr:.3f}")
    ax.set_xlabel("Score threshold"); ax.set_ylabel("Cost (INR lakh)"); ax.set_title("Cost-based threshold (validation set)")
    ax.legend(); _save(fig, path)


def importance_bar(imp, path, top=15):
    imp = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(imp.index, imp.values, color="#3b6fb6")
    ax.set_xlabel("Mean |contribution| to fraud log-odds"); ax.set_title("Global feature importance")
    _save(fig, path)


def weekly_plot(w, path, thr_note=""):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(w["week"], w["pr_auc"], "o-", lw=2, label="PR-AUC")
    ax.plot(w["week"], w["recall@1%FPR"], "s-", lw=2, label="Recall @ 1% FPR")
    ax.set_xlabel("Week (since start of validation period)"); ax.set_ylim(0, 1.02)
    ax2 = ax.twinx(); ax2.bar(w["week"], w["fraud_rate"] * 100, alpha=0.15, color="crimson")
    ax2.set_ylabel("Fraud rate (%)"); ax2.grid(False)
    ax.set_title("Performance over time (static model)" + thr_note); ax.legend(loc="lower left")
    _save(fig, path)


def comparison_bar(df, col, path, title):
    d = df.sort_values(col)
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(d) + 1.6))
    ax.barh(d["experiment"], d[col], color="#3b6fb6")
    for i, v in enumerate(d[col]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel(col); ax.set_title(title); _save(fig, path)


def drift_bar(t, path, warn=0.1, alert=0.25):
    t = t.head(14)[::-1]
    colors = ["crimson" if v >= alert else "orange" if v >= warn else "#3b6fb6" for v in t.psi]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(t.feature, t.psi, color=colors)
    ax.axvline(warn, c="orange", ls="--"); ax.axvline(alert, c="crimson", ls="--")
    ax.set_xlabel("PSI (train vs test)"); ax.set_title("Feature drift"); _save(fig, path)


def retrain_plot(r, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(r.chunk_start, r.static_pr_auc, "o-", lw=2, label="Static model")
    ax.plot(r.chunk_start, r.retrained_pr_auc, "s-", lw=2, label="Retrained weekly (7-day label delay)")
    ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1.02); ax.set_title("Does retraining help?"); ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30); _save(fig, path)
