"""End-to-end training / evaluation pipeline.

    data -> leak-free features -> TIME split -> experiments -> pick best on VALID
         -> business thresholds on VALID -> one-shot evaluation on TEST -> artifacts + reports
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import monitor, reporting
from .data import load_dataset
from .features import build_features, numeric_columns
from .metrics import (bootstrap_ci, best_cost_threshold, evaluate, pr_auc, threshold_at_fpr,
                      threshold_for_precision)
from .model import FraudModel, model_params
from .split import random_split, time_split


def load_config(path="configs/config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


class LogRegBaseline:
    """Simple, honest baseline: scaled numeric features + class-balanced logistic regression."""

    def fit(self, train):
        self.pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(class_weight="balanced", max_iter=500))
        self.cols = numeric_columns(train)
        self.pipe.fit(train[self.cols].astype("float32"), train["is_fraud"])
        return self

    def predict_proba(self, feats):
        return self.pipe.predict_proba(feats[self.cols].astype("float32"))[:, 1]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _tune(cfg, train, valid):
    try:
        import optuna
    except ImportError:
        _log("optuna not installed -> skipping tuning (pip install optuna)")
        return model_params(cfg["model"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    m = cfg["model"]

    def objective(trial):
        p = {"max_leaves": trial.suggest_int("max_leaves", 15, 127, log=True),
             "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
             "n_estimators": trial.suggest_int("n_estimators", 150, 500),
             "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
             "l2": trial.suggest_float("l2", 1e-2, 20, log=True)}
        mdl = FraudModel(p, "none", False, m["backend"], cfg["seed"], m).fit(train, valid)
        return pr_auc(valid.is_fraud, mdl.predict_proba(valid))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    study.optimize(objective, n_trials=m["tune_trials"])
    _log(f"Optuna best valid PR-AUC={study.best_value:.4f} params={study.best_params}")
    return study.best_params


def run_training(cfg: dict, quiet_plots: bool = False) -> dict:
    art, rep = Path(cfg["paths"]["artifacts"]), Path(cfg["paths"]["reports"])
    art.mkdir(exist_ok=True, parents=True)
    rep.mkdir(exist_ok=True, parents=True)
    mcfg, seed = cfg["model"], cfg["seed"]

    _log("Loading data ...")
    raw = load_dataset(cfg)
    _log(f"{len(raw):,} transactions | fraud rate {raw.is_fraud.mean():.2%} | "
         f"{raw.timestamp.min().date()} -> {raw.timestamp.max().date()}")

    _log("Building leak-free features (replaying through the online FeatureStore) ...")
    feats = build_features(raw)
    train, valid, test = time_split(feats, cfg["split"]["train_frac"], cfg["split"]["valid_frac"])
    for n, d in [("train", train), ("valid", valid), ("test", test)]:
        _log(f"  {n:5s}: {len(d):>8,} rows | {d.timestamp.min().date()} -> {d.timestamp.max().date()} "
             f"| fraud {d.is_fraud.mean():.2%}")

    params = _tune(cfg, train, valid) if mcfg.get("tune_trials", 0) > 0 else model_params(mcfg)

    # --------------------------------------------------------- experiments
    specs = [("LogReg baseline", None, None)] + [
        ("GBM (no resampling)", "none", False),
        ("GBM (class weights)", "class_weight", False),
        ("GBM (undersampling)", "undersample", False),
        ("GBM (SMOTE)", "smote", False),
        ("GBM (+ IsolationForest feature)", "none", True),
    ]
    fitted, rows = {}, []
    for name, strat, iso in specs:
        t0 = time.time()
        mdl = LogRegBaseline().fit(train) if strat is None else \
            FraudModel(params, strat, iso, mcfg["backend"], seed, mcfg).fit(train, valid)
        sv, st = mdl.predict_proba(valid), mdl.predict_proba(test)
        thr, _ = best_cost_threshold(valid.is_fraud, sv, valid.amount, cfg["costs"]["review_cost"],
                                     cfg["costs"]["missed_fraud_multiplier"])
        res = evaluate(test.is_fraud.to_numpy(), st, test.amount.to_numpy(), thr, cfg)
        rows.append({"experiment": name, "valid_pr_auc": pr_auc(valid.is_fraud, sv), **res,
                     "fit_seconds": round(time.time() - t0, 1)})
        fitted[name] = (mdl, strat, iso)
        _log(f"  {name:34s} valid PR-AUC={rows[-1]['valid_pr_auc']:.3f} | test PR-AUC={res['pr_auc']:.3f} "
             f"| savings={res['savings_pct']:.1f}%")

    # --- anti-pattern demo: random split inflates results (kept separate from model selection)
    r_tr, r_te = random_split(feats, 0.2, seed)
    leaky = FraudModel(params, "none", False, mcfg["backend"], seed, mcfg).fit(r_tr)
    leaky_pr = pr_auc(r_te.is_fraud, leaky.predict_proba(r_te))
    _log(f"  (anti-pattern) GBM with RANDOM split PR-AUC={leaky_pr:.3f}")

    results = pd.DataFrame(rows)
    gbm_rows = results[results.experiment.str.startswith("GBM")]
    best_name = gbm_rows.sort_values("valid_pr_auc", ascending=False).iloc[0]["experiment"]   # selected on VALID only
    final, strat, iso = fitted[best_name]
    _log(f"Selected on validation PR-AUC: '{best_name}' (backend={final.backend})")

    # ------------------------------------------------- business thresholds
    sv, st = final.predict_proba(valid), final.predict_proba(test)
    c, p = cfg["costs"], cfg["policy"]
    t_review, _ = best_cost_threshold(valid.is_fraud, sv, valid.amount, c["review_cost"], c["missed_fraud_multiplier"])
    t_block = max(threshold_for_precision(valid.is_fraud, sv, p["block_precision"]), t_review)
    t_fpr = threshold_at_fpr(valid.is_fraud, sv, p["fpr_target"])
    test_eval = evaluate(test.is_fraud.to_numpy(), st, test.amount.to_numpy(), t_review, cfg)
    y_te = test.is_fraud.to_numpy()
    ci_pr = bootstrap_ci(y_te, st)
    test_eval["pr_auc_ci95"] = list(ci_pr)
    decisions = np.where(st >= t_block, "block", np.where(st >= t_review, "review", "approve"))
    dec_summary = {d: {"share": float((decisions == d).mean()),
                       "fraud_precision": float(y_te[decisions == d].mean()) if (decisions == d).any() else None}
                   for d in ["approve", "review", "block"]}

    # ------------------------------------------------------------ reports
    importance = final.global_importance(test)
    weekly = monitor.weekly_performance(pd.concat([valid, test]), np.r_[sv, st], t_review, p["fpr_target"])
    drift = monitor.drift_table(train, test, cfg["monitoring"]["psi_warn"], cfg["monitoring"]["psi_alert"])
    score_psi = monitor.score_drift(final.predict_proba(train), st)
    _log("Simulating retraining (respecting label delay) ...")
    retrain = monitor.simulate_retraining(feats, test, final, cfg)

    results.to_csv(rep / "results.csv", index=False)
    weekly.to_csv(rep / "weekly_performance.csv", index=False)
    drift.to_csv(rep / "drift_table.csv", index=False)
    retrain.to_csv(rep / "retrain_simulation.csv", index=False)
    importance.to_csv(rep / "feature_importance.csv", header=["mean_abs_contribution"])

    cols = ["experiment", "valid_pr_auc", "pr_auc", "recall@1%FPR", "precision@top1%", "savings_pct"]
    md = _markdown_table(results[cols].rename(columns={"pr_auc": "test_pr_auc"}).round(3))
    (rep / "results.md").write_text(md + f"\n\nRandom-split anti-pattern PR-AUC: {leaky_pr:.3f}\n")

    if not quiet_plots:
        reporting.pr_curves({"LogReg baseline": (y_te, fitted["LogReg baseline"][0].predict_proba(test)),
                             f"Final: {best_name}": (y_te, st)}, rep / "pr_curve.png")
        reporting.cost_curve(valid.is_fraud.to_numpy(), sv, valid.amount.to_numpy(), cfg, t_review, rep / "cost_curve.png")
        reporting.importance_bar(importance, rep / "feature_importance.png")
        if len(weekly):
            reporting.weekly_plot(weekly, rep / "weekly_performance.png")
        reporting.drift_bar(drift, rep / "drift.png", cfg["monitoring"]["psi_warn"], cfg["monitoring"]["psi_alert"])
        if len(retrain):
            reporting.retrain_plot(retrain, rep / "retrain_simulation.png")
        cmp = results.copy()
        cmp.loc[len(cmp)] = {"experiment": "GBM (RANDOM split - leaky!)", "pr_auc": leaky_pr}
        reporting.comparison_bar(cmp.fillna(0), "pr_auc", rep / "model_comparison.png",
                                 "Test PR-AUC by approach (random split shown for comparison)")

    # ---------------------------------------------------------- artifacts
    final.gbm_params_used = params
    joblib.dump(final, art / "model.joblib")
    hist_start = raw.timestamp.max() - pd.Timedelta(days=8)
    joblib.dump(raw[raw.timestamp >= hist_start].drop(columns=["is_fraud"]), art / "history.joblib")
    meta = {
        "version": f"1.0.0+{strat}{'+iforest' if iso else ''}",
        "selected_experiment": best_name, "backend": final.backend,
        "trained_on": {"rows": int(len(train)), "from": str(train.timestamp.min()), "to": str(train.timestamp.max())},
        "thresholds": {"review": t_review, "block": t_block, "fpr_target_threshold": t_fpr},
        "test_metrics": test_eval, "decision_summary_test": dec_summary,
        "score_psi_train_vs_test": score_psi, "leaky_random_split_pr_auc": leaky_pr,
        "cost_model": cfg["costs"], "params": params,
    }
    (art / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    (rep / "metrics.json").write_text(json.dumps(meta, indent=2, default=float))
    _log("Done. Artifacts ->" + str(art) + " | Reports ->" + str(rep))
    return meta


def _markdown_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))
    return head + body
