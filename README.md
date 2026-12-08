# Leakage-Aware Credit Card Fraud Detection under Fixed Alert Budgets

Code, strictly causal delayed-feedback pipeline, feature manifests, source-data checksums, run timings, aggregate tables, and per-transaction score exports accompanying:

> **Leakage-Aware Credit Card Fraud Detection under Fixed Alert Budgets**  
> Kaushal Rijal, Prabin Acharya, Manoj Baniya, Kshitiz Gajurel, and Pukar Karki  
> Department of Electronics and Computer Engineering, Purwanchal Campus, Institute of Engineering, Tribhuvan University, Dharan, Nepal  
> Submitted to *Purwanchal Campus Journal of Engineering and Technology (PCJET)*

---

## Repository Overview

This repository separates the **archived transductive benchmark audit** from the **strictly causal delayed-feedback rerun**, including their distinct blend-selection procedures:

1. **Archived Retrospective Benchmark & Grid Search (Root Experiment Directories — Tables 5–8, Figure 1, Appendix A)**  
   Evaluates the 88,581-row holdout using a **4,279-candidate constrained 0.025 simplex grid** (`4,277` local candidates plus 2 reference controls: the `current` temporal comparator and the `challenge_best` challenge blend) in `performance_push_frontier/fixed3_all_candidates.csv`, alongside amount-aware weighting (`performance_push_value/`), paired moving-block bootstrap (`B = 5,000`), and the stratified random-split leakage diagnostic (`leakage_inflation_audit/`).
2. **Strictly Causal Delayed-Feedback Rerun (`reconstructed_pipeline/` — Tables 1–4, Table C1)**  
   Implements chronological 70/15/15 splitting, physical holdout-label masking, simulated label-arrival delays (`0`, `7`, and `30` days) with mature-label gating ($t_{\text{avail}} = s + \text{delay} \times 86{,}400 \le t$), 11 composite entity keys, causal rolling transaction histories, a **5-point convex weight grid** `{0, 0.25, 0.50, 0.75, 1.00}` across 3 assessment periods × 3 delays, calibrated expected-benefit admission ($E_i > 0$), entity-clustered and day-blocked bootstrap (`B = 5,000`), and expanding-window folds.

---

## Directory & Artifact Map

| Path | Deliverable / Role in Manuscript |
|---|---|
| `reconstructed_pipeline/src/` | Executable causal pipeline modules (`split.py`, `entities.py`, `features.py`, `models.py`, `blend_search.py`, `evaluate.py`, `bootstrap.py`, `run_pipeline.py`, `run_comparators_and_folds.py`) |
| `reconstructed_pipeline/configs/experiment.yaml` | Full hyperparameter, split, simplex-grid, delay, and bootstrap configuration (seed `42`) |
| `reconstructed_pipeline/artifacts/` | Causal rerun outputs for delays `0`, `7`, and `30` days (`metrics.json`, `bootstrap.csv`, `blend_candidates.csv`, `holdout_scores.csv`, `comparators.json`, `expanding_folds.csv`) |
| `reconstructed_pipeline/full_revision_run.log` | Execution log and run timings |
| `FEATURE_MANIFEST.json` | Exact feature names and counts for all archived views (`479` / `469` / `552` / `617`), causal predictors (`432` / `459`), and 11 composite entity keys |
| `DATA_CHECKSUMS.sha256` | SHA-256 source-data checksums for the Kaggle IEEE-CIS input CSVs |
| `performance_push_frontier/` | Archived 4,279-candidate simplex sweep (`fixed3_all_candidates.csv`, `frontier_sweep.py`, `summary.json`) — **Tables 5, 8** |
| `performance_push_value/` | Archived amount-aware weighting sweep ($\alpha \in \{0, \dots, 1.5\}$) — **Table 8** |
| `adaptive_threshold_experiments/` | Archived base LightGBM, XGBoost, CatBoost, and domain-reweighted ($\alpha \in \{0.75, 1.00\}$) per-transaction score exports |
| `graph_entity_experiments/` | Archived strict row-entity and temporal entity-history LightGBM per-transaction score exports |
| `leakage_inflation_audit/` | Stratified random-split leakage diagnostic — **Appendix A** |
| `delayed_label_operational/`, `cost_sensitive_operational/`, `explanation_drift_monitoring/` | Earlier delayed-label, cost-matrix, and explanation-drift diagnostics |
| `LICENSE` | MIT License |

---

## Dataset Setup (IEEE-CIS Fraud Detection)

Raw Kaggle CSVs are not redistributed in this repository due to file-size limits.

1. Download the **IEEE-CIS Fraud Detection** dataset from Kaggle (`train_transaction.csv`, `train_identity.csv`).
2. Place the CSV files in `reconstructed_pipeline/data/` (ignored by Git).
3. Verify file integrity against `DATA_CHECKSUMS.sha256`:

```bash
shasum -a 256 -c DATA_CHECKSUMS.sha256 --ignore-missing
```

Expected SHA-256 digests:
- `train_transaction.csv`: `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` (`683,351,067` bytes)
- `train_identity.csv`: `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` (`26,529,680` bytes)

---

## Quick Start & Reproduction

### 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r reconstructed_pipeline/requirements.txt
# macOS users may need OpenMP for LightGBM/XGBoost:
# brew install libomp
```

### 2. Self-Check (No Dataset Required)

```bash
cd reconstructed_pipeline
python -m src.run_pipeline --config configs/experiment.yaml --selfcheck
```

### 3. Reproduce Causal Delayed-Feedback Rerun

```bash
cd reconstructed_pipeline
python -m src.run_pipeline --config configs/experiment.yaml --delays 0,7,30
python -m src.run_comparators_and_folds
```

### 4. Reproduce Archived 4,279-Candidate Frontier Sweep

From the repository root (with archived score exports already present in `adaptive_threshold_experiments/` and `graph_entity_experiments/`):

```bash
python performance_push_frontier/frontier_sweep.py
```

---

## License

Released under the [MIT License](LICENSE).
