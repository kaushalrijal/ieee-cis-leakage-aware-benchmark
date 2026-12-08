# Temporal Entity-Graph Experiment Results

This folder is isolated under `tmp/`; the project runtime code was not modified.

## Best Result So Far

Best run:
`validation_selected_final_blend.json`

Chronological split:
70% train, 15% validation for model/weight selection; final model scores use
85% train+validation and the final 15% future test using `TransactionDT`.

Best deployable model:
validation-selected blend of:

- prior strong final train+validation model
- graph row final model
- graph temporal final model

| Model | Test PR-AUC | Precision | Recall | F1 | Alert rate | Captured fraud amount |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior strong final model | 0.637656 | 0.671181 | 0.578657 | 0.621495 | 3.0006% | 42.7730% |
| Graph row final model | 0.633649 | 0.647856 | 0.558547 | 0.599895 | 3.0006% | 44.8531% |
| Graph temporal final model | 0.607876 | 0.640707 | 0.552384 | 0.593276 | 3.0006% | 40.4976% |
| Validation-selected final blend | 0.667353 | 0.694507 | 0.598767 | 0.643094 | 3.0006% | 47.8881% |

The validation-selected final blend improves over the prior strong final model
by `+0.0216` F1 and `+0.0297` PR-AUC at the same fixed 3% alert budget.

Selected validation weights:

- prior strong model: `0.125`
- graph row model: `0.425`
- graph temporal model: `0.450`

The weights were selected on the validation window, then applied once to the
future test window.

## Alternate Operating Point

The final blend captures `47.8881%` of fraud amount at the same 3% alert
budget. The prior strong final model captured `42.7730%`.

## 70% Target Check

The current best validation-selected blend does not reach `0.70` F1 under the
honest temporal protocol.

Best fixed-budget region:

- `2.75%` alert budget: precision `0.7336`, recall `0.5796`, F1 `0.6476`
- `3.00%` alert budget: precision `0.6945`, recall `0.5988`, F1 `0.6431`

Best final-test threshold upper bound for the same blend:

- precision `0.7355`, recall `0.5790`, F1 `0.6479`

So the remaining gap is model ranking quality, not threshold choice.

A combined legacy+graph feature model was also tested in
`hybrid_trainval_final_1200`; it reached only F1 `0.5954`, so it is not a
useful path.

## Evidence That Graph Features Matter

Top temporal-graph model features by gain include:

- `card1_addr1_pemail_fraud_rate_prior`
- `card1_addr1_pemail`
- `card1_addr1`
- `card1_pemail`
- `product_card`
- `full_card`
- `device_id`
- `device_full`
- `card1_addr1_seen_count_prior`
- `card1_addr1_pemail_seen_count_prior`

This means the result is not only a generic LightGBM improvement. The model is
using entity links, entity risk history, and temporal count history.

## Paper Takeaway

The defensible novelty angle is:

Temporal, leakage-safe entity-graph fraud detection for IEEE-CIS, evaluated as
an alert-budgeted operational system instead of only reporting ROC-AUC.

The honest claim is not that this invents graph fraud detection in general. The
claim is narrower and stronger: on IEEE-CIS, temporal entity-graph signals are
complementary to strong tabular features and improve fixed-budget future-test
performance under chronological evaluation.
