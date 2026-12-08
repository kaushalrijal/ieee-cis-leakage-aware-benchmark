# Leakage Inflation Audit / Reproducibility Benchmark

Core project code was not modified. This table is built from existing temp experiment artifacts plus cheap score-file recomputation.

| group | name | policy | alert_rate | precision | recall | f1 | roc_auc | pr_auc | f1_delta_vs_honest_best | protocol |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| honest deployable | temporal entity-graph blend | fixed_3pct | 0.0300 | 0.6948 | 0.5988 | 0.6432 | 0.9433 | 0.6674 | 0.0000 | chronological train/validation selection, final 15% future holdout |
| honest deployable | temporal strong tabular | fixed_budget_3pct | 0.0300 | 0.6712 | 0.5787 | 0.6215 | 0.9170 | 0.6377 | -0.0217 | chronological first 85% train, final 15% future holdout |
| inflated / not deployable | random split strong benchmark | fixed_3pct | 0.0300 | 0.8894 | 0.7628 | 0.8213 | 0.9756 | 0.8664 | 0.1781 | stratified random train/validation/test split |
| inflated / not deployable | future-feature domain reweighting | fixed_budget_0.0300 | 0.0300 | 0.6701 | 0.5777 | 0.6204 | 0.9071 | 0.6204 | -0.0228 | temporal labels, but final future feature distribution used for fitting weights |
| inflated / not deployable | legacy notebook future-fit/random validation | not reported at 3pct |  | 0.9600 | 0.7300 | 0.8300 | 0.9718 |  | 0.1868 | notebook train_test_split with transformer-style encoders/aggregates |
| oracle only | oracle final weight grid | fixed_3pct | 0.0300 | 0.7015 | 0.6046 | 0.6495 | 0.9436 | 0.6687 | 0.0063 | same final holdout, but blend weights selected on final labels |
| oracle only | oracle final threshold | best_final_f1 | 0.0274 | 0.7355 | 0.5790 | 0.6479 | 0.9433 | 0.6674 | 0.0047 | same final holdout, but threshold selected on final labels |

## Defensible Claim

The honest publishable lane is a reproducibility benchmark: IEEE-CIS fraud detection should be reported under chronological, leakage-safe, fixed-alert-budget evaluation. The deployable graph blend reaches F1 0.6432 at a 3% alert budget, while the random-split benchmark reaches F1 0.8213. That gap is evidence of leakage/evaluation inflation, not a deployable model improvement.

## Commands

```bash
tmp/adaptive_threshold_experiments/.venv/bin/python tmp/leakage_inflation_audit/build_audit.py
```
