# Model card - fraud risk scorer

**Intended use:** score card transactions in real time and route them to approve / review / block.
Decisions on `review` should go to a human analyst or a step-up challenge (OTP), never straight to account closure.

**Model:** gradient-boosted trees (LightGBM, or sklearn HistGradientBoosting fallback) on 18 numeric + 4 categorical
features. Selected among variants on *validation* PR-AUC only. Output is a **risk score**, not a calibrated probability
(resampling/class-weighting shifts it).

**Training data:** chronological first 60% of transactions; validation = next 20%; test = final 20% (untouched until reporting).

**Evaluation:** PR-AUC, recall at 1% FPR, precision@top-1%, and a rupee cost model
(review cost per flagged txn; full transaction amount lost on a missed fraud). Bootstrap 95% CI reported for PR-AUC.

**Explanations:** per-transaction top-3 reason codes from TreeSHAP (LightGBM) or background-marginalised occlusion (fallback).
Reason codes explain *what the model used*, not causal fraud mechanisms.

**Known limitations**
- Headline numbers come from a *simulated* dataset - they demonstrate the pipeline, not real-world performance.
  Re-run with IEEE-CIS (`data.source: ieee`) for a real benchmark.
- Labels are assumed complete; in production, chargebacks arrive weeks late and unreviewed approvals are never labelled
  (selection bias - see README "Productionising").
- Adversaries adapt; performance decays (see `reports/weekly_performance.png`) and needs monitoring + retraining.
- The in-memory feature store is single-process.
- Fairness: no demographic features are used, but proxies (country, email domain) can still cause disparate impact; audit before deployment.
