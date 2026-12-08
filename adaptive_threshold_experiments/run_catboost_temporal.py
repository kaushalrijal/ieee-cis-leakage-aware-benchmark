#!/usr/bin/env python3
"""CatBoost temporal validation/final experiment for IEEE-CIS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, roc_auc_score

from run_full_ieee_experiment import load_data, prepare_matrix, split_chronological


DEFAULT_OUT = Path(__file__).resolve().parent / "catboost_temporal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=["validation", "final"], default="validation")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--selected-iterations", type=int, default=0)
    parser.add_argument("--early-stopping", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def fixed_budget_metrics(y: np.ndarray, scores: np.ndarray, budget: float = 0.03) -> dict:
    k = int(round(len(y) * budget))
    idx = np.argpartition(scores, -k)[-k:]
    tp = int(y[idx].sum())
    fp = k - tp
    fn = int(y.sum()) - tp
    precision = tp / max(k, 1)
    recall = tp / max(int(y.sum()), 1)
    return {
        "alerts": k,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate(y: np.ndarray, scores: np.ndarray) -> tuple[dict, pd.DataFrame]:
    rows = []
    for budget in (0.01, 0.02, 0.0275, 0.03, 0.04, 0.05, 0.10):
        row = {"policy": f"fixed_budget_{budget:.4f}"}
        row.update(fixed_budget_metrics(y, scores, budget))
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["f1", "precision"], ascending=False)
    summary = {
        "auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "best_budget_policy": table.iloc[0].to_dict(),
        "fixed_3pct_policy": table.loc[table["policy"] == "fixed_budget_0.0300"].iloc[0].to_dict(),
    }
    return summary, table


def make_split(args: argparse.Namespace) -> tuple:
    df = load_data(args.data_dir, 0)
    train, val, test = split_chronological(df)
    if args.mode == "validation":
        x_train, y_train, x_val, y_val, _, _, features, categorical = prepare_matrix(train, val, val.copy())
        frame = val[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
    else:
        trainval = pd.concat([train, val], ignore_index=True)
        x_train, y_train, x_val, y_val, _, _, features, categorical = prepare_matrix(
            trainval, test.copy(), test.copy()
        )
        frame = test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
    return x_train, y_train, x_val, y_val, features, categorical, frame


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_target, y_target, features, categorical, frame = make_split(args)
    cat_indices = [x_train.columns.get_loc(col) for col in categorical if col in x_train.columns]
    iterations = args.selected_iterations if args.mode == "final" and args.selected_iterations else args.iterations
    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=0.045,
        depth=8,
        l2_leaf_reg=6.0,
        loss_function="Logloss",
        eval_metric="PRAUC",
        random_seed=args.seed,
        random_strength=1.0,
        bootstrap_type="Bernoulli",
        subsample=0.85,
        thread_count=-1,
        allow_writing_files=False,
        verbose=100,
    )
    train_pool = Pool(x_train, y_train, cat_features=cat_indices)
    target_pool = Pool(x_target, y_target, cat_features=cat_indices)
    if args.mode == "validation":
        model.fit(train_pool, eval_set=target_pool, early_stopping_rounds=args.early_stopping, use_best_model=True)
        selected_iterations = int(model.get_best_iteration() + 1)
    else:
        model.fit(train_pool)
        selected_iterations = iterations
    scores = model.predict_proba(target_pool)[:, 1]
    summary, thresholds = evaluate(y_target, scores)
    summary.update(
        {
            "mode": args.mode,
            "features": len(features),
            "categorical_features": len(cat_indices),
            "selected_iterations": selected_iterations,
        }
    )
    prefix = f"{args.mode}_catboost"
    (args.out_dir / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2))
    thresholds.to_csv(args.out_dir / f"{prefix}_thresholds.csv", index=False)
    frame.assign(score=scores).to_csv(args.out_dir / f"{prefix}_scores.csv", index=False)
    model.save_model(str(args.out_dir / f"{prefix}.cbm"))
    print(json.dumps(summary, indent=2), flush=True)
    print(thresholds.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
