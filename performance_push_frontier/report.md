# Operational Frontier Sweep

Leakage rule: all selectors are chosen on validation metrics only; final labels are used only for one-shot reporting.

## Fixed 3% score policies

|claim|selector|precision|recall|f1|roc_auc|pr_auc|amount_rate|
|---|---|---|---|---|---|---|---|
|best_fixed3_f1|local_1_15_12_10_2|0.700790|0.603957|0.648780|0.946470|0.673507|0.479788|
|best_fixed3_pr_auc|local_5_16_10_8_1|0.702672|0.605579|0.650523|0.946554|0.674266|0.480823|
|best_fixed3_net_savings|local_3_18_9_10_0|0.703049|0.605903|0.650871|0.946904|0.675070|0.486348|
|best_fixed3_amount_capture|local_3_18_9_10_0|0.703049|0.605903|0.650871|0.946904|0.675070|0.486348|
|baseline_current|current|0.694769|0.598767|0.643206|0.943326|0.667353|0.478881|
|challenge_best|challenge_best|0.701543|0.604606|0.649477|0.946721|0.673832|0.481222|

## Operational frontiers

|claim|selector|budget|precision|recall|f1|amount_rate|net_savings|
|---|---|---|---|---|---|---|---|
|best_low_budget_precision|challenge_best|0.005000|0.950339|0.136555|0.238798|0.089075|41720.446000|
|best_10pct_recall|current|0.100000|0.280650|0.806357|0.416381|0.765620|327681.763000|
|best_value_5pct|local_5_16_10_8_1|0.050000|0.441635|0.634447|0.520767|0.754115|341773.865000|
|best_value_10pct|current|0.100000|0.273990|0.787220|0.406499|0.860026|371720.421000|
|best_value_overall|current|0.150000|0.191164|0.823873|0.310324|0.924711|380517.283000|

Best fixed-3% model weights are in `summary.json`. Detailed candidate tables are in `fixed3_all_candidates.csv`, `selected_budget_curves.csv`, and `selected_amount_value_curves.csv`.
