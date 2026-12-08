#!/usr/bin/env python3
"""XGBoost temporal validation/final experiment for IEEE-CIS.

This is a separate learner-family check. It reuses the existing leakage-safe
feature matrix from run_full_ieee_experiment.py and writes only tmp artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from run_full_ieee_experiment import load_data, prepare_matrix, split_chronological


DEFAULT_OUT = Path(__file__).resolve().parent / "xgboost_temporal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=["validation", "final"], default="validation")
    parser.add_argument("--rounds", type=int, default=900)
    parser.add_argument("--early-stopping", type=int, default=80)
    parser.add_argument("--selected-rounds", type=int, default=0)
    parser.add_argument("--configs", default="unweighted,weighted")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "threshold": float(threshold),
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "fpr": fp / max(fp + tn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate(name: str, y_true: np.ndarray, scores: np.ndarray) -> tuple[dict, pd.DataFrame]:
    rows = []
    for budget in (0.01, 0.02, 0.0275, 0.03, 0.04, 0.05, 0.10):
        threshold = float(np.quantile(scores, 1 - budget))
        rows.append({"experiment": name, "policy": f"fixed_budget_{budget:.4f}", **metrics(y_true, scores, threshold)})
    table = pd.DataFrame(rows).sort_values(["f1", "precision"], ascending=False)
    return (
        {
            "experiment": name,
            "auc": float(roc_auc_score(y_true, scores)),
            "pr_auc": float(average_precision_score(y_true, scores)),
            "best_budget_policy": table.iloc[0].to_dict(),
            "fixed_3pct_policy": table.loc[table["policy"] == "fixed_budget_0.0300"].iloc[0].to_dict(),
        },
        table,
    )


def base_params(seed: int, weighted: bool, y_train: np.ndarray) -> dict:
    params = {
        "objective": "binary:logistic",
        "eval_metric": ["auc", "aucpr"],
        "tree_method": "hist",
        "learning_rate": 0.035,
        "max_depth": 8,
        "min_child_weight": 25,
        "subsample": 0.86,
        "colsample_bytree": 0.86,
        "reg_alpha": 0.05,
        "reg_lambda": 2.0,
        "max_bin": 256,
        "seed": seed,
        "nthread": -1,
    }
    if weighted:
        pos = int(y_train.sum())
        neg = len(y_train) - pos
        params["scale_pos_weight"] = neg / max(pos, 1)
    return params


def make_split(args: argparse.Namespace) -> tuple:
    df = load_data(args.data_dir, 0)
    train, val, test = split_chronological(df)
    if args.mode == "validation":
        x_train, y_train, x_val, y_val, _, _, features, _ = prepare_matrix(train, val, val.copy())
        frame = val[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
        return x_train, y_train, x_val, y_val, frame, features
    trainval = pd.concat([train, val], ignore_index=True)
    x_train, y_train, x_test, y_test, _, _, features, _ = prepare_matrix(trainval, test.copy(), test.copy())
    frame = test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
    return x_train, y_train, x_test, y_test, frame, features


def train_one(
    name: str,
    weighted: bool,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_target: pd.DataFrame,
    y_target: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame]:
    dtrain = xgb.DMatrix(x_train, label=y_train)
    dtarget = xgb.DMatrix(x_target, label=y_target)
    params = base_params(args.seed, weighted, y_train)
    if args.mode == "validation":
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=args.rounds,
            evals=[(dtarget, "target")],
            early_stopping_rounds=args.early_stopping,
            verbose_eval=50,
        )
        iteration_range = (0, model.best_iteration + 1)
        selected_rounds = int(model.best_iteration + 1)
    else:
        selected_rounds = args.selected_rounds or args.rounds
        model = xgb.train(params, dtrain, num_boost_round=selected_rounds, verbose_eval=False)
        iteration_range = (0, selected_rounds)
    scores = model.predict(dtarget, iteration_range=iteration_range)
    summary, thresholds = evaluate(name, y_target, scores)
    summary["selected_rounds"] = selected_rounds
    summary["weighted"] = weighted
    summary["features"] = int(x_train.shape[1])
    return summary, thresholds, model, scores


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_target, y_target, frame, features = make_split(args)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    summaries = []
    threshold_tables = []
    for config in configs:
        weighted = config == "weighted"
        name = f"{args.mode}_xgb_{config}"
        print(f"training {name}", flush=True)
        summary, thresholds, model, scores = train_one(name, weighted, x_train, y_train, x_target, y_target, args)
        summaries.append(summary)
        threshold_tables.append(thresholds)
        model.save_model(str(args.out_dir / f"{name}.json"))
        frame.assign(score=scores).to_csv(args.out_dir / f"{name}_scores.csv", index=False)

    comparison = pd.DataFrame(summaries).sort_values(["pr_auc", "auc"], ascending=False)
    thresholds = pd.concat(threshold_tables, ignore_index=True)
    comparison.to_csv(args.out_dir / f"{args.mode}_comparison.csv", index=False)
    thresholds.to_csv(args.out_dir / f"{args.mode}_thresholds.csv", index=False)
    (args.out_dir / f"{args.mode}_summary.json").write_text(json.dumps(summaries, indent=2))
    pd.Series(features).to_csv(args.out_dir / "features.csv", index=False, header=["feature"])
    print(
        thresholds.sort_values(["f1", "precision"], ascending=False)
        [["experiment", "policy", "precision", "recall", "f1", "alerts", "tp", "fp", "fn"]]
        .head(20)
        .to_string(index=False),
        flush=True,
    )
    print(comparison[["experiment", "auc", "pr_auc", "selected_rounds"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
