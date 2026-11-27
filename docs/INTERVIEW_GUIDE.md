# Interview guide - how to talk about this project

## 30-second pitch
"I built a real-time fraud detection system. Fraud is ~1% of traffic and patterns drift, so I evaluated strictly on future data,
optimised a rupee cost model instead of a 0.5 threshold, and used one feature store for both training and serving to avoid
train/serve skew. The model approves, reviews or blocks with reason codes, and I monitor drift and simulate retraining with label delay."

## Questions you should expect (and the answers this repo gives you)
1. **Why not a random split?** Fraud drifts; random splits let the model see the future and memorise rings. Time split mimics deployment. (I also measured both.)
2. **Why PR-AUC, not accuracy/ROC-AUC?** ~1% prevalence: a model that approves everything is 99% accurate; ROC-AUC hides the precision problem. I report recall@1%FPR and precision@top-k.
3. **How did you choose the threshold?** Cost model: review cost vs full amount lost; exact minimiser on validation, applied once to test. Block tier needs ≥90% validation precision.
4. **Did SMOTE help?** No demonstrable difference - gaps are inside the bootstrap CI. Gradient boosting vs logistic regression was the real gain (0.35 → 0.88).
5. **What's train/serve skew and how did you avoid it?** Batch features are produced by replaying data through the same `FeatureStore` the API uses; a unit test asserts equality, another asserts no look-ahead.
6. **How would you catch fraud rings?** Device-sharing feature (distinct other cards on a device) - top-3 feature in importance. Next step: a real graph (connected components / GNN embeddings).
7. **Feature drift vs concept drift?** Max PSI was 0.018 but PR-AUC still dipped: behaviour changed, inputs didn't. So I monitor labelled performance, not just PSI.
8. **Labels arrive late - how do you retrain?** Simulation trains only on data older than 7 days. In production: delayed-label join, champion/challenger, shadow mode.
9. **What breaks in production?** Selection bias (blocked txns unlabelled), single-process store, adversarial adaptation, calibration, fairness proxies. All listed in README.
10. **What would you change with real data?** Swap in IEEE-CIS, tune with Optuna, add target-encoded/graph features, calibrate, and re-derive thresholds from real business costs.

## Resume bullets (replace numbers with your IEEE-CIS results)
- Built an end-to-end fraud detection system (feature store, LightGBM, FastAPI, Docker, Streamlit) with strictly time-based evaluation; reached 0.88 PR-AUC and 90% recall at 1% FPR on a held-out future period, cutting simulated fraud cost by 77% vs no model.
- Engineered leak-free velocity, recency and device-sharing (fraud-ring) features via a single feature store shared by training and serving, verified by unit tests for train/serve parity and no look-ahead.
- Derived a cost-optimal approve/review/block policy and SHAP reason codes; monitored PSI drift and weekly decay and simulated label-delayed retraining.
