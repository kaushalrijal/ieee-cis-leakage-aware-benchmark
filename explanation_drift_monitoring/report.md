# Explanation Drift Monitoring

Temp-only diagnostic experiment. Core project code was untouched.

## Monitor

Score = Jensen-Shannon divergence between validation and future-window mean absolute LightGBM contribution mass grouped by feature family.
Contribution values are sampled and tree-capped for speed; use a larger cap for final paper tables.
Per-window Precision@K/Recall@K use final future labels and are diagnostic only, not tuned.

## Baseline

{
  "experiment": "current_validation_selected",
  "weights": {
    "base42": 0.125,
    "graph_row42": 0.425,
    "graph_temporal42": 0.45,
    "row_seed7_800": 0.0
  },
  "leaky_weight_selection": false,
  "alerts": 2657,
  "precision": 0.6947685359427926,
  "recall": 0.5987674343172235,
  "f1": 0.6432055749128919,
  "tp": 1846,
  "fp": 811,
  "fn": 1237,
  "tn": 84687,
  "auc": 0.9433263247050631,
  "pr_auc": 0.6673527939828298,
  "brier": 0.01897810399532318,
  "captured_amount_rate": 0.4788808123011039
}

## Highest explanation drift windows

```csv
variant,window,explanation_family_js_vs_validation,score_js_vs_validation,transaction_amt_psi_vs_validation,precision_at_budget,recall_at_budget,f1_at_budget,top_explanation_families
row,2,0.0043631171905257745,0.0007428045311673409,0.007250935078830603,0.4706766917293233,0.46577380952380953,0.4682124158563949,V:0.272;C:0.156;card:0.110;D:0.097;device_identity:0.089
row,1,0.0036827842634112777,0.0028624698416213233,0.001386750140583946,0.5503759398496241,0.5398230088495575,0.5450483991064781,V:0.284;C:0.151;card:0.135;D:0.105;transaction:0.070
row,4,0.0023231658011233247,0.002309326026637794,0.003066054203459195,0.631578947368421,0.4656319290465632,0.5360561582641992,V:0.271;C:0.158;card:0.128;D:0.102;device_identity:0.075
row,3,0.0015026392104325868,0.0012519780023344047,0.0044424249983094155,0.5774436090225564,0.4620938628158845,0.5133689839572192,V:0.257;C:0.163;card:0.130;D:0.110;transaction:0.073
```

## Read

This is publishable as an observability/diagnostic lane if framed as explainability drift monitoring.
It is not a score improvement: no threshold, model, or ensemble was changed.
