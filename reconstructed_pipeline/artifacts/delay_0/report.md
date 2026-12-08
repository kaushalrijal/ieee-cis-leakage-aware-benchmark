# Reconstruction run: label delay 0 days

The holdout was label-masked.  The blend, threshold, amount alpha, and calibration were frozen on validation before holdout scoring.

- Validation winner: `local_0_21_6_8_5`
- Weights: `{"domain075": 0.2, "domain100": 0.125, "graph_row": 0.525, "graph_temporal": 0.15}`
- Recovered grid candidates: `4279`
- Frozen validation threshold: `0.31302019`
- Amount alpha (5% budget): `0.75`

## Holdout policies

| Policy | Alerts | Precision | Recall | F1 | Captured amount | Net savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| winner_top_k | 2657 | 0.680843 | 0.586766 | 0.630314 | 45.7611% | 210657.920 |
| baseline_top_k | 2657 | 0.692134 | 0.596497 | 0.640767 | 46.3920% | 213771.001 |
| challenge_top_k | 2657 | 0.690252 | 0.594875 | 0.639024 | 46.3484% | 213541.206 |
| equal_weight_top_k | 2657 | 0.683854 | 0.589361 | 0.633101 | 43.9918% | 202389.048 |
| amt_heuristic_top_k | 2657 | 0.056831 | 0.048978 | 0.052613 | 34.3061% | 148574.330 |
| standalone_base | 2657 | 0.670305 | 0.577684 | 0.620557 | 42.8698% | 196940.011 |
| standalone_graph_row | 2657 | 0.637561 | 0.549465 | 0.590244 | 42.4021% | 194308.701 |
| standalone_graph_temporal | 2657 | 0.645465 | 0.556276 | 0.597561 | 41.8896% | 192007.128 |
| standalone_domain075 | 2657 | 0.658638 | 0.567629 | 0.609756 | 42.2193% | 193730.274 |
| standalone_domain100 | 2657 | 0.657885 | 0.566980 | 0.609059 | 41.9749% | 192572.806 |
| winner_frozen_validation_threshold | 2898 | 0.647343 | 0.608498 | 0.627320 | 48.9505% | 224765.943 |
| winner_daily_quota | 2672 | 0.668413 | 0.579306 | 0.620678 | 43.2258% | 198562.264 |
| winner_rolling_mature_budget | 2448 | 0.710784 | 0.564385 | 0.629181 | 41.3591% | 190685.904 |
| winner_expected_benefit | 2657 | 0.481370 | 0.414856 | 0.445645 | 62.8916% | 288454.499 |
| winner_amount_5pct | 4429 | 0.421991 | 0.606228 | 0.497604 | 72.2461% | 326473.754 |

## Net-savings sensitivity

| Review cost | TP | FP | Captured fraud amount | Net savings |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1809 | 848 | 214897.920 | 214897.920 |
| 1 | 1809 | 848 | 214897.920 | 214049.920 |
| 5 | 1809 | 848 | 214897.920 | 210657.920 |
| 10 | 1809 | 848 | 214897.920 | 206417.920 |
| 15 | 1809 | 848 | 214897.920 | 202177.920 |
| 25 | 1809 | 848 | 214897.920 | 193697.920 |
| 50 | 1809 | 848 | 214897.920 | 172497.920 |

## Caveats

- Scaffold scores are retrained models, not the recovered score exports; headline manuscript numbers are not expected bit-for-bit.
- The recovered delayed-label benchmark froze models; delay > 0 here retrains on matured labels as a revision extension.
- Expected-benefit ranking and cluster/day bootstrap are revision additions.
- The domain-adaptation component is transductive: it uses unlabeled target-window features.
- Alert conventions differ: frontier round=2,657; global/daily ceil=2,658/2,672.
