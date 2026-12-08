# Temporal Entity-Graph Experiments

Temporary workspace for testing a publishable IEEE-CIS novelty direction:
dynamic entity-graph fraud features under chronological evaluation.

Core project code is untouched.

Run:

```bash
../adaptive_threshold_experiments/.venv/bin/python run_graph_entity_experiment.py --self-check
../adaptive_threshold_experiments/.venv/bin/python run_graph_entity_experiment.py --max-rows 120000 --rounds 350 --early-stopping 45 --out-dir smoke_results_v3
../adaptive_threshold_experiments/.venv/bin/python run_graph_entity_experiment.py --rounds 700 --early-stopping 70 --out-dir full_results_70_15_15
../adaptive_threshold_experiments/.venv/bin/python run_graph_entity_experiment.py --variants row,temporal_graph --rounds 1000 --early-stopping 100 --out-dir full_results_70_15_15_round1000_row_temporal
```

The runner compares:

- `row`: row-level tabular baseline.
- `static_graph`: row features plus training-window entity counts, amount stats, and fraud-risk priors.
- `temporal_graph`: static graph features plus causal prior counts, recency, amount history, and entity-neighborhood uniqueness.

Validation chooses thresholds. Test labels are only used for final reporting.

Current best result is summarized in `RESULTS.md`.

Current best final test score:

- validation-selected final blend
- fixed 3% alert budget
- PR-AUC `0.667353`
- precision `0.694507`
- recall `0.598767`
- F1 `0.643094`
