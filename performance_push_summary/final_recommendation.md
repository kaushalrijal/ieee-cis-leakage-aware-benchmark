# Performance Push Recommendation

All deployable selectors below were chosen on validation data only and evaluated once on the final chronological holdout.

## Best honest results

| Use case | Policy | Budget | Precision | Recall | F1 | Other strong metric |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Best fixed-budget operational model | `0.075 * base + 0.45 * graph_row + 0.225 * graph_temporal + 0.25 * domain_alpha_075` | 3.00% | 0.7030 | 0.6059 | 0.6509 | PR-AUC 0.6751, selected by validation net savings |
| Best validation-selected F1 budget | Current blend + validation-selected alert budget | 2.75% | 0.7339 | 0.5796 | 0.6477 | 2435 alerts, fewer false positives |
| Best high-precision story | Challenge blend | 0.50% | 0.9503 | 0.1366 | 0.2388 | 95.0% of reviewed alerts are fraud |
| Best high-recall story | Current blend | 10.00% | 0.2807 | 0.8064 | 0.4164 | catches 80.6% of fraud cases |
| Best fraud-dollar story | PR-AUC-selected blend `* TransactionAmt` | 5.00% | 0.4416 | 0.6344 | 0.5208 | captures 75.41% of fraud amount |
| Max net-savings story | Current score `* TransactionAmt` | 15.00% | 0.1912 | 0.8239 | 0.3103 | captures 92.47% of fraud amount |

## Baseline

Current fixed 3% blend:

- Precision: 0.6948
- Recall: 0.5988
- F1: 0.6432
- PR-AUC: 0.6674
- Captured fraud amount: 47.89%

Random review at 3% would catch about 3% of frauds with precision near the final fraud rate, 3.48%. The model is not worse than random; the stronger explanation is fixed analyst-capacity fraud ranking.

## Recommendation

Use two headline results:

1. **Fixed-budget operational model:** validation net-savings selection improves the 3% alert-budget model from F1 0.6432 to 0.6509, PR-AUC 0.6674 to 0.6751, recall 0.5988 to 0.6059, and precision 0.6948 to 0.7030.
2. **Operational value:** amount-aware ranking captures 75.41% of fraud dollars at 5% alerts and 92.47% at 15% alerts, useful when the paper argues fraud loss reduction instead of classifier purity.

Use the fixed-3% net-savings-selected blend as the main model improvement table because it improves F1, recall, precision, PR-AUC, ROC-AUC, captured amount, and net savings without changing the alert budget.

Drop invariant-feature selection as a main method. Keep delayed labels and explanation drift as monitoring/operational sections unless rolling retraining is added.

## Latest frontier artifact

- `tmp/performance_push_frontier/report.md`
- `tmp/performance_push_frontier/summary.json`
- `tmp/performance_push_frontier/fixed3_all_candidates.csv`
- `tmp/performance_push_frontier/fixed3_shortlist_full_metrics.csv`

## Oracle diagnostic

The best final-label-only fixed-3% candidate in the same grid reaches F1 0.6551, but its validation F1 is only 0.6289. Do not report it as deployable. The deployable result is F1 0.6509 selected by validation net savings.
