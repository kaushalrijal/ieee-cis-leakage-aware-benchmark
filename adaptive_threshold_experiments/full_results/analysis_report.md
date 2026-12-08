# Full IEEE-CIS Adaptive Threshold Experiment

Dataset: train_transaction + train_identity, chronological 70/15/15 split.
Rows: train 413378, validation 88581, future test 88581.

## Model quality

- Validation ROC-AUC: 0.928832
- Validation PR-AUC: 0.601096
- Validation Brier: 0.031625
- Validation ECE@10: 0.067419
- Test ROC-AUC: 0.911826
- Test PR-AUC: 0.535058
- Test Brier: 0.036809
- Test ECE@10: 0.072268

## Best deployable threshold result

Best F1 policy selected without test tuning: `val_budget_2pct`.

- Threshold: 0.759820
- Alerts: 1840 (2.08% of test transactions)
- Precision: 0.686413
- Recall: 0.409666
- F1: 0.513102
- Captured fraud amount: 122982.12 (26.19% of fraudulent test amount)

## Test-only ceiling check

Oracle best-F1 threshold on test, not deployable: 0.738032.
Precision 0.663082, recall 0.420045, F1 0.514297.

## Interpretation

The static validation-chosen 2% alert budget is the best current deployable policy.
The PSI drift scores on this chronological test slice are low, so the drift-only adaptive threshold does not move and does not improve over the validation F1 threshold.
The current branch idea of adding drift into the risk score while also thresholding is not the best research direction; threshold-only alert-budget adaptation is cleaner and performs better here.
