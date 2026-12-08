#!/usr/bin/env python3
"""Train final temporal model on train+validation and evaluate future test."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from run_full_ieee_experiment import (
    OUT_DIR,
    expected_calibration_error,
    load_data,
    prepare_matrix,
    split_chronological,
)


OUT = OUT_DIR.parent / "temporal_trainval_final"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-pos-weight", action="store_true")
    return parser.parse_args()


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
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


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(Path("datasets"), 0)
    train, val, test = split_chronological(df)
    trainval = pd.concat([train, val], ignore_index=True)
    x_train, y_train, _, _, x_test, y_test, features, _ = prepare_matrix(trainval, test.copy(), test.copy())

    pos = int(y_train.sum())
    neg = len(y_train) - pos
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
    if args.scale_pos_weight:
        params["scale_pos_weight"] = neg / max(pos, 1)
    model = lgb.train(params, lgb.Dataset(x_train, label=y_train), num_boost_round=args.rounds)
    scores = model.predict(x_test)

    rows = []
    for budget in (0.01, 0.02, 0.03, 0.05, 0.10):
        rows.append({"policy": f"fixed_budget_{int(budget * 100)}pct", **metrics(y_test, scores, np.quantile(scores, 1 - budget))})
    rows.append({"policy": "static_0.50", **metrics(y_test, scores, 0.5)})
    results = pd.DataFrame(rows).sort_values("f1", ascending=False)
    summary = {
        "train_rows": int(len(trainval)),
        "test_rows": int(len(test)),
        "test_auc": float(roc_auc_score(y_test, scores)),
        "test_average_precision": float(average_precision_score(y_test, scores)),
        "test_brier": float(brier_score_loss(y_test, scores)),
        "test_ece_10bin": expected_calibration_error(y_test, scores),
        "best_budget_policy": results.iloc[0].to_dict(),
    }
    results.to_csv(args.out_dir / "threshold_results.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(score=scores).to_csv(
        args.out_dir / "test_scores.csv", index=False
    )
    model.save_model(str(args.out_dir / "lightgbm_trainval.txt"))
    pd.Series(features).to_csv(args.out_dir / "features.csv", index=False, header=["feature"])
    print(json.dumps(summary, indent=2))
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
