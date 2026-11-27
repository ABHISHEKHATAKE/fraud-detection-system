| experiment | valid_pr_auc | test_pr_auc | recall@1%FPR | precision@top1% | savings_pct |
|---|---|---|---|---|---|
| LogReg baseline | 0.086 | 0.061 | 0.0 | 0.002 | 33.274 |
| GBM (no resampling) | 0.261 | 0.193 | 0.146 | 0.373 | 40.403 |
| GBM (class weights) | 0.25 | 0.189 | 0.141 | 0.364 | 36.515 |
| GBM (undersampling) | 0.25 | 0.187 | 0.143 | 0.355 | 39.051 |
| GBM (SMOTE) | 0.25 | 0.179 | 0.133 | 0.344 | 36.497 |
| GBM (+ IsolationForest feature) | 0.256 | 0.188 | 0.143 | 0.373 | 40.272 |

Random-split anti-pattern PR-AUC: 0.366
