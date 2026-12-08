# Delayed-Label Operational Fraud Detection

Leakage rule: final test labels are used only after each simulated decision for scoring. Rolling policies can use a label only when `TransactionDT + delay <= current_day_start`.

## Inputs

- Base scores: `tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/test_scores.csv`
- Graph row scores: `tmp/graph_entity_experiments/graph_trainval_final_1200/row_test_scores.csv`
- Temporal graph scores: `tmp/graph_entity_experiments/graph_trainval_final_1200/temporal_graph_test_scores.csv`
- Validation-selected blend weights: `tmp/graph_entity_experiments/validation_selected_final_blend.json`
- Final-test rows: `88581` from TransactionDT `13151880` to `15811131`

## Metrics

| Delay | Policy | Alerts | Alert rate | Precision@K | Recall@K | F1@K | Captured fraud amount | PR-AUC | Delta F1 vs honest |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | global_top3pct | 2658 | 3.0006% | 0.694507 | 0.598767 | 0.643094 | 47.8881% | 0.667353 | +0.000000 |
| 0 | daily_top3pct | 2672 | 3.0164% | 0.670659 | 0.581252 | 0.622763 | 45.5990% | 0.667353 | -0.020331 |
| 0 | rolling_mature_budget_threshold | 1004 | 1.1334% | 0.678287 | 0.220889 | 0.333252 | 16.3273% | 0.667353 | -0.309842 |
| 0 | rolling_mature_f1_threshold | 1328 | 1.4992% | 0.733434 | 0.315926 | 0.441623 | 25.3194% | 0.667353 | -0.201470 |
| 7 | global_top3pct | 2658 | 3.0006% | 0.694507 | 0.598767 | 0.643094 | 47.8881% | 0.667353 | +0.000000 |
| 7 | daily_top3pct | 2672 | 3.0164% | 0.670659 | 0.581252 | 0.622763 | 45.5990% | 0.667353 | -0.020331 |
| 7 | rolling_mature_budget_threshold | 1315 | 1.4845% | 0.650951 | 0.277652 | 0.389268 | 21.5041% | 0.667353 | -0.253826 |
| 7 | rolling_mature_f1_threshold | 1713 | 1.9338% | 0.701109 | 0.389556 | 0.500834 | 30.5230% | 0.667353 | -0.142260 |
| 14 | global_top3pct | 2658 | 3.0006% | 0.694507 | 0.598767 | 0.643094 | 47.8881% | 0.667353 | +0.000000 |
| 14 | daily_top3pct | 2672 | 3.0164% | 0.670659 | 0.581252 | 0.622763 | 45.5990% | 0.667353 | -0.020331 |
| 14 | rolling_mature_budget_threshold | 1766 | 1.9937% | 0.634768 | 0.363607 | 0.462363 | 27.8334% | 0.667353 | -0.180730 |
| 14 | rolling_mature_f1_threshold | 2143 | 2.4193% | 0.671022 | 0.466429 | 0.550325 | 36.6438% | 0.667353 | -0.092768 |
| 30 | global_top3pct | 2658 | 3.0006% | 0.694507 | 0.598767 | 0.643094 | 47.8881% | 0.667353 | +0.000000 |
| 30 | daily_top3pct | 2672 | 3.0164% | 0.670659 | 0.581252 | 0.622763 | 45.5990% | 0.667353 | -0.020331 |
| 30 | rolling_mature_budget_threshold | 2672 | 3.0164% | 0.670659 | 0.581252 | 0.622763 | 45.5990% | 0.667353 | -0.020331 |
| 30 | rolling_mature_f1_threshold | 2672 | 3.0164% | 0.670659 | 0.581252 | 0.622763 | 45.5990% | 0.667353 | -0.020331 |
| 0 | leaky_final_label_oracle_diagnostic | 2427 | 2.7399% | 0.735476 | 0.578982 | 0.647913 | 45.7232% | 0.667353 | +0.004819 |

## Verdict

- Honest benchmark reproduced: global top-3% blend F1 `0.643094` with precision `0.694507`, recall `0.598767`, TP `1846`, FP `812`.
- Best non-leaky delayed-label policy here: `global_top3pct` at `0` day delay, F1 `0.643094`.
- Best mature-label recalibration attempt: `rolling_mature_budget_threshold` at `30` day delay, F1 `0.622763`; it underspent or matched the alert budget and did not beat the baseline.
- Publishability: useful operational framing, not a new state-of-the-art result yet. The frozen-model alert-budget policies do not beat the current honest F1 benchmark.
- Next valid upgrade would be rolling retraining or calibration on mature train/validation labels only; that is a larger experiment and was skipped here.
