#!/usr/bin/env python3
"""Train a LightGBM validation model on configurable chronological fractions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_full_ieee_experiment import load_data, prepare_matrix


DEFAULT_OUT = Path(__file__).resolve().parent / "fractional_validation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-frac", type=float, default=0.75)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--rounds", type=int, default=900)
    parser.add_argument("--early-stopping", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def split(df: pd.DataFrame, train_frac: float, val_frac: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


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


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data_dir, 0)
    train, val, test = split(df, args.train_frac, args.val_frac)
    print(
        f"rows train={len(train)} val={len(val)} test={len(test)} "
        f"fraud_rates={train.isFraud.mean():.4f}/{val.isFraud.mean():.4f}/{test.isFraud.mean():.4f}",
        flush=True,
    )
    x_train, y_train, x_val, y_val, _, _, features, _ = prepare_matrix(train, val, test)
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.025,
        "num_leaves": 192,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.86,
        "bagging_fraction": 0.88,
        "bagging_freq": 1,
        "lambda_l1": 0.05,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "seed": args.seed,
        "num_threads": -1,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=args.rounds,
        valid_sets=[lgb.Dataset(x_val, label=y_val, reference=None)],
        callbacks=[lgb.early_stopping(args.early_stopping), lgb.log_evaluation(100)],
    )
    scores = model.predict(x_val, num_iteration=model.best_iteration)
    summary = {
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "features": len(features),
        "best_iteration": int(model.best_iteration),
        "val_auc": float(roc_auc_score(y_val, scores)),
        "val_pr_auc": float(average_precision_score(y_val, scores)),
        "fixed_3pct": fixed_budget_metrics(y_val, scores, 0.03),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    val[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(score=scores).to_csv(
        args.out_dir / "val_scores.csv", index=False
    )
    pd.Series(features).to_csv(args.out_dir / "features.csv", index=False, header=["feature"])
    model.save_model(str(args.out_dir / "lightgbm.txt"))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
