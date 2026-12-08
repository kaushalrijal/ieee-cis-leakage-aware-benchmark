# Adaptive Threshold Experiments

Temporary read-only experiment workspace for branch `new`.

Core project code is untouched. Scripts here test policy mechanics and, when
dependencies/data are available, can score local artifacts.

Full IEEE-CIS run:

```bash
tmp/adaptive_threshold_experiments/.venv/bin/kaggle auth login
tmp/adaptive_threshold_experiments/.venv/bin/python tmp/adaptive_threshold_experiments/run_full_ieee_experiment.py --download
```

The runner writes results to `tmp/adaptive_threshold_experiments/full_results/`.
