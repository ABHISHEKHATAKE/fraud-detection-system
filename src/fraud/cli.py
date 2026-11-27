"""CLI:  python -m fraud <command>

  generate-data   write the synthetic dataset to data/transactions.csv
  train           run the full pipeline (features, experiments, thresholds, reports, artifacts)
  benchmark       measure single-transaction scoring latency (p50/p95/p99)
  monitor         drift report for a CSV of recent transactions vs training reference
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .train import load_config, run_training


def cmd_generate(cfg, a):
    from .data import load_dataset
    df = load_dataset(cfg)
    out = Path(cfg["paths"]["raw_data"]); out.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} rows -> {out} (fraud rate {df.is_fraud.mean():.2%})")


def cmd_benchmark(cfg, a):
    from .data import load_dataset
    from .scorer import Scorer
    s = Scorer(cfg["paths"]["artifacts"])
    raw = load_dataset(cfg)
    sample = raw.tail(a.n).drop(columns=["is_fraud"]).to_dict("records")
    for r in sample[:50]:                                  # warm-up
        s.score(dict(r), commit=False)
    lat = []
    for r in sample:
        t0 = time.perf_counter(); s.score(dict(r), commit=True); lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    res = {"n": len(lat), "mean_ms": lat.mean(), "p50_ms": np.percentile(lat, 50),
           "p95_ms": np.percentile(lat, 95), "p99_ms": np.percentile(lat, 99),
           "throughput_tps_single_thread": 1000 / lat.mean()}
    Path(cfg["paths"]["reports"]).mkdir(exist_ok=True)
    (Path(cfg["paths"]["reports"]) / "latency.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: round(float(v), 2) for k, v in res.items()}, indent=2))


def cmd_monitor(cfg, a):
    import joblib
    from .data import load_dataset
    from .features import build_features
    from .monitor import drift_table
    raw = load_dataset(cfg) if not a.csv else pd.read_csv(a.csv, parse_dates=["timestamp"])
    feats = build_features(raw)
    cut = feats.timestamp.quantile(0.6)
    ref, cur = feats[feats.timestamp <= cut], feats[feats.timestamp > feats.timestamp.quantile(0.8)]
    print(drift_table(ref, cur).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(prog="fraud")
    ap.add_argument("command", choices=["generate-data", "train", "benchmark", "monitor"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--n", type=int, default=2000, help="benchmark: number of transactions")
    ap.add_argument("--csv", default=None, help="monitor: CSV in canonical schema")
    ap.add_argument("--tune", type=int, default=None, help="train: Optuna trials")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.tune is not None:
        cfg["model"]["tune_trials"] = a.tune
    {"generate-data": cmd_generate, "train": lambda c, x: run_training(c),
     "benchmark": cmd_benchmark, "monitor": cmd_monitor}[a.command](cfg, a)


if __name__ == "__main__":
    main()
