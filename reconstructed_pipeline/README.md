# IEEE-CIS Causal Operational Fraud Pipeline

Modular, leakage-aware evaluation pipeline for the IEEE-CIS Fraud Detection benchmark:

- Chronological 70/15/15 split (`413,378` train / `88,581` validation / `88,581` holdout with `3,083` frauds)
- Physical holdout-label masking during feature construction and scoring
- Simulated label-arrival delays (`0`, `7`, and `30` days) with mature-label gating
- Seeded LightGBM, XGBoost, and CatBoost configurations (seed `42`)
- Constrained 0.025 simplex grid (`4,279` candidates) and causal 5-point convex blend selection
- Fixed-budget metrics, validation-frozen thresholds, and rolling daily quotas
- Calibrated expected-benefit admission ($E_i > 0$) and review-cost sensitivity
- Entity-clustered and day-blocked bootstrap (`B = 5,000`)

---

## 1. Quick Start

Use a Python environment with `pandas`, `numpy`, `scikit-learn`, `PyYAML`, `lightgbm`, `xgboost`, and `catboost`:

```bash
cd reconstructed_pipeline
python -m pip install -r requirements.txt

# Self-check (no dataset or LightGBM import required):
python -m src.run_pipeline --config configs/experiment.yaml --selfcheck

# Fast real-data smoke run (5,000 chronological rows):
python -m src.run_pipeline --config configs/experiment.yaml \
    --max-rows 5000 --delays 0 --output-dir artifacts_smoke

# Full run across 0-, 7-, and 30-day label delays:
python -m src.run_pipeline --config configs/experiment.yaml --delays 0,7,14,30
```

Place the Kaggle CSV files (`train_transaction.csv`, `train_identity.csv`) in `data/`, or override the location with `--data-dir` / `IEEE_CIS_DATA_DIR`.

On macOS, LightGBM and XGBoost require the OpenMP runtime:

```bash
brew install libomp
```

---

## 2. Protocol Specifications

- **Chronological split:** Deterministic sort by `(TransactionDT, TransactionID)` using `mergesort`, partitioned into `70% / 15% / 15%` (`413,378 / 88,581 / 88,581` rows; holdout contains `3,083` frauds and `469,608.521` dataset amount units).
- **Entity keys & rolling windows:** 11 composite entity keys (`|` delimiter and `__nan__` missing token for graph keys; `_` and `nan` for base keys) and 5 rolling entities over `1 h` (`3,600 s`), `1 d` (`86,400 s`), and `7 d` (`604,800 s`) windows.
- **Label-delay gating:** A fraud label from transaction time $s$ is usable at decision time $t$ only when:
  ```text
  TransactionDT + label_delay_days * 86400 <= t
  ```
  Immature training rows are excluded, and supervised entity priors use only labels matured by the window start (or by each training row's timestamp). Holdout `isFraud` labels are stripped before feature construction and used only for final evaluation.
- **Alert-budget conventions:** `round(88,581 * 0.03) = 2,657` alerts is used for fixed-3% evaluation (`budget.convention: round`), while per-day `ceil` (`budget.daily_quota_convention: ceil`) is used for daily quota replay.

---

## 3. Module Map

| Module | Responsibility |
|---|---|
| `src/split.py` | Load/merge/sort, chronological split, holdout masking, audit assertions, random-split diagnostic |
| `src/entities.py` | Composite entity keys, entity lists, and rolling window definitions |
| `src/features.py` | Tabular, row-entity, static-graph, and temporal-graph views with mature-label gating |
| `src/models.py` | Seeded LightGBM, XGBoost, and CatBoost wrappers and domain-reweighting classifier |
| `src/blend_search.py` | 4,279-candidate simplex generator, validation-only selection, and amount-alpha sweep |
| `src/evaluate.py` | Top-k metrics, frozen thresholds, daily quotas, expected-benefit admission, and cost sensitivity |
| `src/bootstrap.py` | Entity-clustered and day-blocked bootstrap (`B = 5,000`) |
| `src/run_pipeline.py` | Two-stage validation/final orchestration, self-check, and report writer |
| `src/run_comparators_and_folds.py` | Plain LightGBM/XGBoost/CatBoost comparators and expanding-window folds |

---

## 4. Outputs

For each delay (`delay_0`, `delay_7`, `delay_30`), `artifacts/delay_<n>/` contains:

- `metrics.json` — data audit, feature-view summaries, blend weights, policy metrics, sensitivity sweeps, and bootstrap intervals
- `report.md` — summary policy table
- `blend_candidates.csv` — validation candidate table
- `holdout_scores.csv` — holdout component and ensemble scores (label-free)
- `bootstrap.csv` — entity-cluster and day-block percentile intervals

Root `artifacts/` also contains `comparators.json` and `expanding_folds.csv`.
