| experiment | valid_pr_auc | test_pr_auc | recall@1%FPR | precision@top1% | savings_pct |
|---|---|---|---|---|---|
| LogReg baseline | 0.264 | 0.11 | 0.021 | 0.061 | 41.93 |
| GBM (no resampling) | 0.596 | 0.478 | 0.404 | 0.852 | 60.008 |
| GBM (class weights) | 0.581 | 0.467 | 0.391 | 0.848 | 60.87 |
| GBM (undersampling) | 0.586 | 0.476 | 0.4 | 0.848 | 59.791 |
| GBM (SMOTE) | 0.473 | 0.378 | 0.348 | 0.775 | 47.772 |
| GBM (+ IsolationForest feature) | 0.591 | 0.479 | 0.408 | 0.846 | 60.002 |

Random-split anti-pattern PR-AUC: 0.724
