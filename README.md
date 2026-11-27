# 🛡️ Real-Time Fraud Detection System

An end-to-end, **cost-aware** fraud detection project: leak-free feature engineering, honest time-based
evaluation, explainable real-time scoring API, drift monitoring and a retraining simulation.
Built to demonstrate how fraud ML is actually done in industry, not "SMOTE + XGBoost + 99% accuracy".

| Test set (strictly *future* data) | Value |
|---|---|
| PR-AUC (95% bootstrap CI) | **0.878** (0.840 - 0.915) vs 0.352 for logistic regression |
| Recall @ 1% false-positive rate | **90.3%** |
| Precision @ top 1% of traffic | **52.3%** |
| Business cost saved vs "no model" | **77%** (INR 2.99 lakh on 36.8K transactions) |
| Scoring latency (single thread, incl. reason codes) | **p50 9 ms · p99 37 ms** |

> **Honest note:** these numbers come from the built-in *simulator* (3 fraud typologies + 2 more, legitimate look-alikes,
> concept drift). They prove the pipeline works and make method comparisons meaningful; they are **not** a claim about real-world
> fraud rates. Drop in IEEE-CIS (see below) to get real-data numbers and put *those* on your resume.

---

## What makes this different

| Typical project | This project |
|---|---|
| Random train/test split | **Chronological split** (train < valid < test); thresholds chosen on valid, test touched once |
| Accuracy / ROC-AUC | **PR-AUC, recall@1%FPR, precision@top-k + bootstrap CIs** |
| Threshold = 0.5 | **Rupee cost model**: review cost per flag vs the *actual amount* lost on a missed fraud → exact optimal threshold |
| pandas rolling features in a notebook | **One `FeatureStore` for training and serving** → zero train/serve skew (unit-tested) |
| Only per-card features | **Graph-style feature**: distinct cards seen on the same device (catches fraud rings) |
| "SMOTE helps!" | SMOTE / class-weights / undersampling / IsolationForest **compared honestly** - differences are within noise |
| Model in a notebook | FastAPI service with **approve / review / block** + **reason codes**, Docker, Streamlit dashboard |
| Ignores deployment reality | **Label-delay-aware retraining simulation**, PSI drift monitoring, weekly performance decay |

## Architecture

```
 raw txns ──► FeatureStore.compute()/update()  ◄──────────────┐   same code path
 (CSV / IEEE-CIS)      │ strictly-prior velocity, recency,    │   (no train/serve skew)
                       │ new-device/country, device-sharing   │
                       ▼                                      │
        time split ► experiments ► pick on VALID ► thresholds on VALID ► one-shot TEST report
                       │                                  │
                       ▼                                  ▼
               artifacts/model.joblib              approve < t_review ≤ review < t_block ≤ block
                       │                            (t_review = min expected cost,
                       ▼                             t_block = ≥90% precision on valid)
   POST /score ─► Scorer ─► risk score + decision + top-3 reason codes (TreeSHAP) ─► Streamlit / clients
                       │
                       └─► monitoring: PSI drift · weekly PR-AUC · retrain-vs-static simulation
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make train          # ~2 min: features → 6 experiments → thresholds → reports/ + artifacts/
make test           # unit + end-to-end + API tests
make api            # http://localhost:8000/docs
make dashboard      # http://localhost:8501
make benchmark      # latency percentiles
# or: docker compose up   (bakes a trained model into the image)
```

Score a transaction:

```bash
curl -s -X POST localhost:8000/score -H 'content-type: application/json' -d @examples/txn.json
```
```json
{"risk_score": 0.94, "decision": "block",
 "reasons": [{"feature": "hour", "reason": "Unusual time of day (hour 2)", ...},
             {"feature": "card_txn_count_1h", "reason": "3 transactions on this card in the last hour", ...},
             {"feature": "email_domain", "reason": "Email domain: tempmail.xyz", ...}],
 "latency_ms": 11.2}
```

## Results (all on the held-out future TEST period)

| Experiment | valid PR-AUC | test PR-AUC | recall@1%FPR | precision@top1% | cost saved |
|---|---|---|---|---|---|
| LogReg baseline | 0.632 | 0.352 | 0.461 | 0.256 | 27% |
| GBM (no resampling) | 0.895 | 0.871 | 0.894 | 0.515 | 76% |
| GBM (class weights) | 0.896 | 0.867 | 0.880 | 0.518 | 76% |
| GBM (undersampling) | 0.896 | 0.846 | 0.880 | 0.510 | 73% |
| **GBM (SMOTE)** ← selected on valid | 0.902 | 0.878 | 0.903 | 0.523 | 77% |
| GBM (+ IsolationForest score) | 0.895 | 0.861 | 0.885 | 0.512 | 78% |

**How to read this (the important part):**
- The big, real jump is **logistic regression → gradient boosting** (+0.5 PR-AUC): velocity/device interactions are non-linear.
- The resampling variants differ by ~0.03 PR-AUC while the **bootstrap CI is ±0.04** - i.e. *no resampling strategy is demonstrably better*.
  Selecting SMOTE was just "highest on validation"; don't claim SMOTE helps.
- A random split scored 0.898 vs 0.871 for the time split. The gap is small *here* because every feature is strictly causal; with
  leakier features or real data it is typically much larger. The pipeline reports it so you can see it either way.
- Decision buckets on test: **approve** 97.4% of traffic (0.06% fraud), **review** 2.0% (1.9% fraud), **block** 0.6% (**82.7% fraud**).
- **Monitoring insight:** max feature PSI was only 0.018 (inputs look stable) yet the final test week's PR-AUC fell to ~0.6.
  That is *concept drift* - fraud behaviour changed, not the input distribution - which is why label-based performance monitoring
  matters and PSI alone is not enough. Weekly retraining (with a 7-day label delay) recovered only ~0.04 PR-AUC on that week, and that
  week has just 26 frauds, so treat it as noisy.

Figures: `reports/pr_curve.png`, `cost_curve.png`, `feature_importance.png`, `weekly_performance.png`, `drift.png`,
`retrain_simulation.png`, `model_comparison.png`.

## Using real data (IEEE-CIS)

1. Download `train_transaction.csv` and `train_identity.csv` from the Kaggle *IEEE-CIS Fraud Detection* competition into `data/ieee/`.
2. In `configs/config.yaml` set `data.source: ieee`.
3. `make train`. (Feature building replays ~590K rows through the store - allow a few minutes.)

`data.load_ieee` maps columns to the canonical schema (card proxy = card1+card2+card3+card5+addr1, device = DeviceInfo).
Expect lower, more realistic numbers - report those. Set `model.tune_trials: 30` for Optuna tuning.

## Project layout

```
configs/config.yaml     all experiment, cost-model and policy settings
src/fraud/data.py       synthetic simulator + IEEE-CIS loader (same schema)
src/fraud/features.py   FeatureStore: velocity, recency, behaviour, device-sharing (train == serve)
src/fraud/split.py      chronological split (+ random split anti-pattern for comparison)
src/fraud/metrics.py    PR-AUC, recall@FPR, precision@k, exact cost-optimal threshold, bootstrap CI
src/fraud/model.py      LightGBM/sklearn backends, imbalance strategies (own SMOTE), explanations
src/fraud/train.py      experiment runner, threshold policy, artifacts, reports
src/fraud/scorer.py     real-time scoring + reason codes        src/fraud/api.py  FastAPI
src/fraud/monitor.py    PSI drift, weekly decay, retrain simulation
app/dashboard.py        Streamlit: KPIs, live simulator, experiments, monitoring
tests/                  feature correctness & parity, metrics, split, e2e training, API
```

## Design decisions & trade-offs

- **Why the review threshold is not 0.5:** expected cost = `review_cost × #flagged + Σ amount of missed frauds`. One sort + cumulative
  sums gives the exact minimiser (verified against brute force in tests).
- **Why a block tier:** auto-block only where validation precision ≥ 90%; the grey zone goes to review/OTP, bounding customer friction.
- **Why reasons come from the model:** LightGBM → exact TreeSHAP (`pred_contrib`); sklearn fallback → background-marginalised occlusion.
- **Scores are not probabilities:** class weights/SMOTE shift them. Thresholds are set on score, not interpreted as P(fraud).
- **Label delay:** the retraining simulation only trains on data older than 7 days, as chargebacks arrive late.

## Productionising (what I would do next)

- Replace the in-memory `FeatureStore` with Redis/Feast (the API is single-worker for this reason).
- Stream scores/decisions to Kafka; join late labels for continuous evaluation; schedule retraining (Airflow/Prefect) gated by performance checks.
- Handle **selection bias** (blocked transactions never get labels) with a small random-approve holdout / exploration traffic.
- Add calibration (isotonic) if downstream systems need probabilities; add fairness audits on country/email proxies.
- Shadow-mode deployment and champion/challenger before enabling auto-block.

## Verification status

Run in the build environment: data generation, feature building, full training (sklearn backend), scoring + reason codes, latency
benchmark, IEEE-CIS loader on a miniature file, and 13 unit/e2e tests (all pass).
**Not executed there (no network/packages):** the LightGBM backend, FastAPI/uvicorn, Streamlit, Docker build, Optuna, GitHub CI -
the code is written for them and `tests/test_pipeline.py::test_api_roundtrip` covers the API, but run `make test` once on your machine
and tell me/fix anything that surfaces. With LightGBM installed, numbers will differ slightly from the table above.

See `MODEL_CARD.md` for intended use and limitations, and `docs/INTERVIEW_GUIDE.md` for talking points.
