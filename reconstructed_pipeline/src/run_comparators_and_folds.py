"""Run plain chronological XGBoost/CatBoost comparators and expanding-window folds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import evaluate, features, models, run_pipeline, split


def main() -> None:
    cfg_path = Path("configs/experiment.yaml")
    config = run_pipeline._resolve(run_pipeline.load_config(cfg_path), cfg_path)
    run_pipeline.set_seeds(int(config["project"].get("seed", 42)))

    data_cfg = {**config["data"], **config["split"]}
    bundle = split.prepare_data(data_cfg, max_rows=0, data_dir="data")
    budget = float(config["budget"]["rate"])
    convention = str(config["budget"]["convention"])
    review_cost = float(config["budget"]["review_cost"])

    # 1. Plain chronological XGBoost and CatBoost on base view (Train+Val -> Holdout)
    train_all = (
        pd.concat([bundle.train, bundle.validation], ignore_index=True)
        .sort_values(["TransactionDT", "TransactionID"], kind="mergesort")
        .reset_index(drop=True)
    )
    truth = bundle.holdout_truth.copy().reset_index(drop=True)
    y = truth["isFraud"].to_numpy(dtype=np.int8)
    amounts = truth["TransactionAmt"].to_numpy(dtype=float)
    dt = truth["TransactionDT"].to_numpy(dtype=np.int64)
    txn = truth["TransactionID"].to_numpy(dtype=np.int64)
    k = evaluate.budget_count(len(truth), budget, convention)

    # Validation stage for early stopping rounds
    val_mats = features.build_view_matrices(bundle.train, bundle.validation, "base", config, 0)
    final_mats = features.build_view_matrices(train_all, bundle.holdout, "base", config, 0)

    comparators: dict[str, Any] = {}

    # Plain LightGBM (base)
    lgb_val, _ = run_pipeline._train_view(val_mats, "base", config, "validation")
    lgb_params = models.fit_lightgbm_params(config, "base", final_mats.y_train, False)
    lgb_final = models.train_lightgbm(
        final_mats.X_train,
        final_mats.y_train,
        None,
        None,
        lgb_params,
        rounds=lgb_val.selected_rounds,
        early_stopping=0,
        categorical=[],
    )
    lgb_scores = models.predict_lightgbm(lgb_final.model, final_mats.X_eval, best_iteration=False)
    comparators["plain_chronological_lightgbm"] = evaluate.budget_metrics(
        y, lgb_scores, amounts, budget, convention, review_cost, dt=dt, txn=txn
    )
    comparators["plain_chronological_lightgbm"]["rounds"] = int(lgb_val.selected_rounds)

    # Plain XGBoost (base)
    xgb_val = models.train_xgboost(
        val_mats.X_train,
        val_mats.y_train,
        val_mats.X_eval,
        val_mats.y_eval,
        config["models"]["xgboost"],
        rounds=int(config["models"]["final_rounds"]["xgboost"]),
        early_stopping=int(config["models"]["early_stopping"]["xgboost"]),
        weighted=False,
        seed=int(config["models"]["seed"]),
    )
    xgb_final = models.train_xgboost(
        final_mats.X_train,
        final_mats.y_train,
        None,
        None,
        config["models"]["xgboost"],
        rounds=xgb_val.selected_rounds,
        early_stopping=0,
        weighted=False,
        seed=int(config["models"]["seed"]),
    )
    xgb_scores = models.predict_xgboost(xgb_final.model, final_mats.X_eval)
    comparators["plain_chronological_xgboost"] = evaluate.budget_metrics(
        y, xgb_scores, amounts, budget, convention, review_cost, dt=dt, txn=txn
    )
    comparators["plain_chronological_xgboost"]["rounds"] = int(xgb_val.selected_rounds)

    # Plain CatBoost (base, 600 rounds)
    cb_val = models.train_catboost(
        val_mats.X_train,
        val_mats.y_train,
        val_mats.X_eval,
        val_mats.y_eval,
        config["models"]["catboost"],
        iterations=int(config["models"]["final_rounds"]["catboost"]),
        early_stopping=int(config["models"]["early_stopping"]["catboost"]),
        categorical=[],
        seed=int(config["models"]["seed"]),
    )
    cb_final = models.train_catboost(
        final_mats.X_train,
        final_mats.y_train,
        None,
        None,
        config["models"]["catboost"],
        iterations=cb_val.selected_rounds,
        early_stopping=0,
        categorical=[],
        seed=int(config["models"]["seed"]),
    )
    cb_scores = models.predict_catboost(cb_final.model, final_mats.X_eval)
    comparators["plain_chronological_catboost"] = evaluate.budget_metrics(
        y, cb_scores, amounts, budget, convention, review_cost, dt=dt, txn=txn
    )
    comparators["plain_chronological_catboost"]["rounds"] = int(cb_val.selected_rounds)

    # 2. Expanding-window retraining folds (Reviewer 1.5):
    # Train on [0, f), validate on last 10% of train, evaluate on [f, f+0.10)
    full_df = pd.concat([bundle.train, bundle.validation, bundle.holdout_truth], ignore_index=True)
    full_df = full_df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)
    n = len(full_df)
    fold_rows = []
    for idx, train_frac in enumerate((0.50, 0.60, 0.70, 0.80), start=1):
        tr_end = int(n * train_frac)
        ev_end = int(n * (train_frac + 0.10))
        val_start = int(n * (train_frac - 0.10))
        tr_sub = full_df.iloc[:val_start].copy()
        va_sub = full_df.iloc[val_start:tr_end].copy()
        tr_full = full_df.iloc[:tr_end].copy()
        ev_raw = full_df.iloc[tr_end:ev_end].copy()
        ev_masked, ev_truth = split.mask_holdout_labels(ev_raw)

        # Tune rounds on va_sub
        m_val = features.build_view_matrices(tr_sub, va_sub, "base", config, 0)
        trained_val, val_sc = run_pipeline._train_view(m_val, "base", config, "validation")
        tau = evaluate.freeze_threshold(val_sc, budget=budget, convention=convention)

        # Fit on tr_full, score ev_masked
        m_ev = features.build_view_matrices(tr_full, ev_masked, "base", config, 0)
        p = models.fit_lightgbm_params(config, "base", m_ev.y_train, False)
        trained_ev = models.train_lightgbm(
            m_ev.X_train, m_ev.y_train, None, None, p, rounds=trained_val.selected_rounds, early_stopping=0, categorical=[]
        )
        ev_sc = models.predict_lightgbm(trained_ev.model, m_ev.X_eval, best_iteration=False)

        ev_y = ev_truth["isFraud"].to_numpy(dtype=np.int8)
        ev_amt = ev_truth["TransactionAmt"].to_numpy(dtype=float)
        ev_dt = ev_truth["TransactionDT"].to_numpy(dtype=np.int64)
        ev_txn = ev_truth["TransactionID"].to_numpy(dtype=np.int64)

        m_frozen = evaluate.threshold_metrics(ev_y, ev_sc, ev_amt, tau, review_cost=review_cost)
        m_topk = evaluate.budget_metrics(ev_y, ev_sc, ev_amt, budget, convention, review_cost, dt=ev_dt, txn=ev_txn)
        fold_rows.append({
            "fold": idx,
            "train_rows": len(tr_full),
            "eval_rows": len(ev_truth),
            "eval_frauds": int(ev_y.sum()),
            "eval_prevalence": float(ev_y.mean()),
            "frozen_tau": float(tau),
            "frozen_alerts": int(m_frozen["alerts"]),
            "frozen_tp": int(m_frozen["tp"]),
            "frozen_fp": int(m_frozen["fp"]),
            "frozen_precision": float(m_frozen["precision"]),
            "frozen_recall": float(m_frozen["recall"]),
            "frozen_f1": float(m_frozen["f1"]),
            "topk_alerts": int(m_topk["alerts"]),
            "topk_tp": int(m_topk["tp"]),
            "topk_precision": float(m_topk["precision"]),
            "topk_recall": float(m_topk["recall"]),
            "topk_f1": float(m_topk["f1"]),
            "roc_auc": float(m_topk["roc_auc"]),
            "pr_auc": float(m_topk["pr_auc"]),
        })

    out_dir = Path(config["project"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparators.json").write_text(json.dumps(run_pipeline._jsonable(comparators), indent=2) + "\n")
    pd.DataFrame(fold_rows).to_csv(out_dir / "expanding_folds.csv", index=False)
    print("Saved comparators.json and expanding_folds.csv")


if __name__ == "__main__":
    main()
