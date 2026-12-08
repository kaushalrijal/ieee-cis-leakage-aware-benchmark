# Performance Push F1

Core project code was not modified. All inputs are existing score artifacts.

## Best Validation-Selected Selector

- selector: core_plus_row7_best_val_f1_budget_selected
- transform: raw
- models: base42+graph_row42+graph_temporal42+graph_row7
- weights_json: {"base42": 0.1, "graph_row42": 0.2, "graph_temporal42": 0.5, "graph_row7": 0.2}
- selected_budget: 0.0275
- final_f1: 0.6455237404856832
- final_precision: 0.7314168377823409
- final_recall: 0.577684073953941
- final_tp: 1781
- final_fp: 654
- final_alerts: 2435
- final_pr_auc: 0.6683071361354064
- final_auc: 0.9441892395037519
- final_captured_amount_rate: 0.4574968689718472

## Best Validation-Selected Fixed 3% Selector

- selector: core_plus_row7_best_val_f1_at_3pct
- transform: raw
- models: base42+graph_row42+graph_temporal42+graph_row7
- weights_json: {"base42": 0.1, "graph_row42": 0.0, "graph_temporal42": 0.4, "graph_row7": 0.5}
- selected_budget: 0.03
- val_f1: 0.6418669942095105
- final_f1: 0.6418118466898955
- final_precision: 0.693263078660143
- final_recall: 0.5974699967564061
- final_tp: 1842
- final_fp: 815
- final_alerts: 2657
- final_pr_auc: 0.6681656297988123

## Current Blend At Fixed 3%

- final_f1: 0.6432055749128919
- final_precision: 0.6947685359427926
- final_recall: 0.5987674343172235
- final_tp: 1846
- final_fp: 811
- final_alerts: 2657
- final_pr_auc: 0.6673527634993223

## Final-Sorted Diagnostic

This row is not a deployable selector because choosing it would compare candidates on final labels.

- selector: core_plus_domain1_best_val_f1_at_3pct
- models: base42+graph_row42+graph_temporal42+domain_alpha1
- weights_json: {"base42": 0.0, "graph_row42": 0.4, "graph_temporal42": 0.3, "domain_alpha1": 0.3}
- selected_budget: 0.03
- val_f1: 0.6404632391647658
- final_f1: 0.6515679442508711
- final_precision: 0.7038012796386902
- final_recall: 0.6065520596821278
- final_pr_auc: 0.6740843711704178

## Oracle Diagnostic

Final-label weight/budget selection is not deployable; it is included only as an upper-bound diagnostic.

- selector: oracle_final_labels_core3_budget_and_weights
- weights_json: {"base42": 0.225, "graph_row42": 0.6, "graph_temporal42": 0.175}
- selected_budget: 0.0275
- final_f1: 0.6527727437477348
- final_precision: 0.7396303901437372
- final_recall: 0.5841712617580279
- final_tp: 1801
- final_fp: 634
- final_pr_auc: 0.669138218372971
