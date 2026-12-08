# Reconstruction run: label delay 7 days

The holdout was label-masked.  The blend, threshold, amount alpha, and calibration were frozen on validation before holdout scoring.

- Validation winner: `local_0_16_6_12_6`
- Weights: `{"domain075": 0.3, "domain100": 0.15, "graph_row": 0.4, "graph_temporal": 0.15}`
- Recovered grid candidates: `4279`
- Frozen validation threshold: `0.46003630`
- Amount alpha (5% budget): `0.5`

## Holdout policies

| Policy | Alerts | Precision | Recall | F1 | Captured amount | Net savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| winner_top_k | 2657 | 0.661648 | 0.570224 | 0.612544 | 45.1094% | 207342.568 |
| baseline_top_k | 2657 | 0.658638 | 0.567629 | 0.609756 | 44.7582% | 205653.332 |
| challenge_top_k | 2657 | 0.660143 | 0.568926 | 0.611150 | 45.3094% | 208261.713 |
| equal_weight_top_k | 2657 | 0.665412 | 0.573467 | 0.616028 | 45.9174% | 211187.010 |
| amt_heuristic_top_k | 2657 | 0.056831 | 0.048978 | 0.052613 | 34.3061% | 148574.330 |
| standalone_base | 2657 | 0.665412 | 0.573467 | 0.616028 | 43.6485% | 200531.946 |
| standalone_graph_row | 2657 | 0.619119 | 0.533571 | 0.573171 | 43.4830% | 199139.800 |
| standalone_graph_temporal | 2657 | 0.649228 | 0.559520 | 0.601045 | 42.3449% | 194195.466 |
| standalone_domain075 | 2657 | 0.654498 | 0.564061 | 0.605923 | 44.7592% | 205602.821 |
| standalone_domain100 | 2657 | 0.654498 | 0.564061 | 0.605923 | 44.7592% | 205602.821 |
| winner_frozen_validation_threshold | 2262 | 0.726348 | 0.532922 | 0.614780 | 40.5941% | 187538.250 |
| winner_daily_quota | 2672 | 0.648578 | 0.562115 | 0.602259 | 45.1263% | 207221.994 |
| winner_rolling_mature_budget | 2601 | 0.662053 | 0.558547 | 0.605911 | 44.4398% | 204298.136 |
| winner_expected_benefit | 2657 | 0.556643 | 0.479728 | 0.515331 | 59.6964% | 274449.401 |
| winner_amount_5pct | 4429 | 0.445699 | 0.640285 | 0.525559 | 70.8806% | 320586.475 |

## Net-savings sensitivity

| Review cost | TP | FP | Captured fraud amount | Net savings |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1758 | 899 | 211837.568 | 211837.568 |
| 1 | 1758 | 899 | 211837.568 | 210938.568 |
| 5 | 1758 | 899 | 211837.568 | 207342.568 |
| 10 | 1758 | 899 | 211837.568 | 202847.568 |
| 15 | 1758 | 899 | 211837.568 | 198352.568 |
| 25 | 1758 | 899 | 211837.568 | 189362.568 |
| 50 | 1758 | 899 | 211837.568 | 166887.568 |

## Caveats

- Scaffold scores are retrained models, not the recovered score exports; headline manuscript numbers are not expected bit-for-bit.
- The recovered delayed-label benchmark froze models; delay > 0 here retrains on matured labels as a revision extension.
- Expected-benefit ranking and cluster/day bootstrap are revision additions.
- The domain-adaptation component is transductive: it uses unlabeled target-window features.
- Alert conventions differ: frontier round=2,657; global/daily ceil=2,658/2,672.
