# Reconstruction run: label delay 30 days

The holdout was label-masked.  The blend, threshold, amount alpha, and calibration were frozen on validation before holdout scoring.

- Validation winner: `local_6_10_6_12_6`
- Weights: `{"base": 0.15, "domain075": 0.3, "domain100": 0.15, "graph_row": 0.25, "graph_temporal": 0.15}`
- Recovered grid candidates: `4279`
- Frozen validation threshold: `0.35206710`
- Amount alpha (5% budget): `0.75`

## Holdout policies

| Policy | Alerts | Precision | Recall | F1 | Captured amount | Net savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| winner_top_k | 2657 | 0.621377 | 0.535517 | 0.575261 | 44.1995% | 202534.654 |
| baseline_top_k | 2657 | 0.622507 | 0.536490 | 0.576307 | 44.6605% | 204714.486 |
| challenge_top_k | 2657 | 0.619872 | 0.534220 | 0.573868 | 44.6091% | 204438.330 |
| equal_weight_top_k | 2657 | 0.623636 | 0.537464 | 0.577352 | 44.1343% | 202258.328 |
| amt_heuristic_top_k | 2657 | 0.056831 | 0.048978 | 0.052613 | 34.3061% | 148574.330 |
| standalone_base | 2657 | 0.611592 | 0.527084 | 0.566202 | 41.9143% | 191672.914 |
| standalone_graph_row | 2657 | 0.574332 | 0.494972 | 0.531707 | 41.1750% | 187706.271 |
| standalone_graph_temporal | 2657 | 0.607076 | 0.523192 | 0.562021 | 41.2171% | 188338.855 |
| standalone_domain075 | 2657 | 0.610087 | 0.525787 | 0.564808 | 42.2142% | 193061.708 |
| standalone_domain100 | 2657 | 0.610087 | 0.525787 | 0.564808 | 42.2142% | 193061.708 |
| winner_frozen_validation_threshold | 1996 | 0.745992 | 0.482971 | 0.586336 | 35.9958% | 166504.463 |
| winner_daily_quota | 2672 | 0.610778 | 0.529355 | 0.567159 | 43.9305% | 201101.565 |
| winner_rolling_mature_budget | 2672 | 0.610778 | 0.529355 | 0.567159 | 43.9305% | 201101.565 |
| winner_expected_benefit | 2657 | 0.499435 | 0.430425 | 0.462369 | 59.7401% | 273894.766 |
| winner_amount_5pct | 4429 | 0.388801 | 0.558547 | 0.458466 | 72.6934% | 327839.184 |

## Net-savings sensitivity

| Review cost | TP | FP | Captured fraud amount | Net savings |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1651 | 1006 | 207564.654 | 207564.654 |
| 1 | 1651 | 1006 | 207564.654 | 206558.654 |
| 5 | 1651 | 1006 | 207564.654 | 202534.654 |
| 10 | 1651 | 1006 | 207564.654 | 197504.654 |
| 15 | 1651 | 1006 | 207564.654 | 192474.654 |
| 25 | 1651 | 1006 | 207564.654 | 182414.654 |
| 50 | 1651 | 1006 | 207564.654 | 157264.654 |

## Caveats

- Scaffold scores are retrained models, not the recovered score exports; headline manuscript numbers are not expected bit-for-bit.
- The recovered delayed-label benchmark froze models; delay > 0 here retrains on matured labels as a revision extension.
- Expected-benefit ranking and cluster/day bootstrap are revision additions.
- The domain-adaptation component is transductive: it uses unlabeled target-window features.
- Alert conventions differ: frontier round=2,657; global/daily ceil=2,658/2,672.
