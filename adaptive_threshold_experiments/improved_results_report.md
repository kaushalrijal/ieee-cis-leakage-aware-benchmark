# Improved IEEE-CIS experiment results

All core project code stayed untouched. These are temp-only experiments.

                              experiment  test_auc  test_pr_auc                    best_policy  precision   recall       f1  alerts  alert_rate
                   random_strong_ceiling  0.975590     0.866351                    val_best_f1   0.872271 0.773475 0.819908    2748    0.031022
    temporal_ensemble_selected_by_val_f1  0.913863     0.557800 prob_blend_strong_weight_0.700   0.619066 0.507622 0.557833    2528    0.028539
                temporal_strong_features  0.894671     0.542933                    val_best_f1   0.651060 0.478106 0.551337    2264    0.025559
temporal_ensemble_selected_by_val_pr_auc  0.917190     0.559609 prob_blend_strong_weight_0.500   0.578716 0.511515 0.543044    2725    0.030763
                       temporal_baseline  0.911826     0.535058                val_budget_2pct   0.686413 0.409666 0.513102    1840    0.020772

## Read this correctly

- Random split strong model gives the conventionally good headline: ROC-AUC 0.975590, PR-AUC 0.866351, F1 0.819908.
- Temporal split is much harder. The best temporal threshold result improved from F1 0.513102 to 0.557833 using feature/model ensembling selected on validation.
- The adaptive drift threshold still does not help on the natural temporal holdout because PSI drift is low; alert-budget thresholding is the useful adaptive piece.
- For a paper, report random split only as a benchmark/ceiling. Make temporal results the honest deployment setting.
