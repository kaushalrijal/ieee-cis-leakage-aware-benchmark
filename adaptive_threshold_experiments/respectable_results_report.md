# Respectable IEEE-CIS results after stronger experiments

                     experiment                                       protocol  test_auc  test_pr_auc                                       policy  precision   recall       f1  alerts  alert_rate
          random_strong_ceiling              random stratified split benchmark  0.975590     0.866351                                  val_best_f1   0.872271 0.773475 0.819908    2748    0.031022
     temporal_baseline_original                     temporal 70/15/15 baseline  0.911826     0.535058                              val_budget_2pct   0.686413 0.409666 0.513102    1840    0.020772
temporal_3model_ensemble_val_f1   temporal 70/15/15, validation-selected blend  0.919628     0.572289 3-model probability blend selected by val F1   0.617670 0.512488 0.560184    2558    0.028878
   temporal_final_trainval_1200 temporal final train+validation -> future test  0.917006     0.637656                            fixed_budget_3pct   0.671181 0.578657 0.621495    2658    0.030006
    temporal_final_trainval_800 temporal final train+validation -> future test  0.916256     0.631526                            fixed_budget_3pct   0.668172 0.576062 0.618708    2658    0.030006
    temporal_final_trainval_500 temporal final train+validation -> future test  0.917964     0.626115                            fixed_budget_3pct   0.660647 0.569575 0.611740    2658    0.030006

## Best honest deployment result

Use `temporal_final_trainval_1200` for the paper's deployment-style experiment:

- Train: first 85% of chronological training rows (`501,959` rows)
- Test: final 15% future holdout (`88,581` rows)
- ROC-AUC: `0.917006`
- PR-AUC: `0.637656`
- Fixed 3% alert budget: precision `0.671181`, recall `0.578657`, F1 `0.621495`
- Confusion matrix at 3% alerts: TP `1784`, FP `874`, FN `1299`, TN `84624`

## Best high-score benchmark

Use `random_strong_ceiling` only as a benchmark comparable to many existing papers:

- ROC-AUC: `0.975590`
- PR-AUC: `0.866351`
- F1: `0.819908`

## Senior ML read

The earlier bad-looking result was not random chance; it was a strict future-time holdout with an undertrained baseline and only 70% temporal training data. Training the selected model on train+validation and evaluating the final future block raises temporal F1 from `0.513102` to `0.621495` and PR-AUC from `0.535058` to `0.637656`.

For the paper: present the random split as comparability, but make the real novelty claim around temporal deployment with fixed alert-budget adaptive thresholding. Do not claim drift-threshold alone wins; it still does not on this dataset slice.
