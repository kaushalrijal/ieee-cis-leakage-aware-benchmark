# Temporal Entity-Graph IEEE-CIS Experiments

All files in this folder are temporary experiment artifacts. Core project code was untouched.

## Best deployable result

- Experiment: `blend_row_temporal_graph_w0.50`
- Test ROC-AUC: 0.912294
- Test PR-AUC: 0.576028
- Policy: `val_best_f1`
- Precision: 0.654132
- Recall: 0.513461
- F1: 0.575323
- Alerts: 2420 (2.7320%)
- Captured fraud amount rate: 39.6662%

## Reference baselines from prior tmp run

- random_strong_ceiling: F1=0.819908, PR-AUC=0.866351, policy=val_best_f1
- temporal_ensemble_selected_by_val_f1: F1=0.557833, PR-AUC=0.557800, policy=prob_blend_strong_weight_0.700
- temporal_strong_features: F1=0.551337, PR-AUC=0.542933, policy=val_best_f1

## Interpretation

This tests a real novelty candidate: temporal entity-graph history for IEEE-CIS.
The graph features are causal: counts, recency, amount history, and uniqueness use only prior transactions.
Validation/test supervised entity-risk features use only the training window labels.
