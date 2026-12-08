#!/usr/bin/env python3
"""Train strong features on recent train+validation windows only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from run_full_ieee_experiment import load_data, prepare_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path("tmp/adaptive_threshold_experiments/late_window_final"))
    parser.add_argument("--fractions", default="0.35,0.50,0.65,0.80,1.00")
    parser.add_argument("--rounds", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def split_85_15(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(df) * 0.85)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float, amounts: np.ndarray) -> dict:
    pred = scores >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "threshold": float(threshold),
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "captured_amount_rate": float(amounts[(pred == 1) & (y == 1)].sum() / amounts[y == 1].sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def train_one(train: pd.DataFrame, test: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, list[str]]:
    x_train, y_train, _, _, x_test, _, features, _ = prepare_matrix(train, test.copy(), test.copy())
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
    model = lgb.train(params, lgb.Dataset(x_train, label=y_train), num_boost_round=args.rounds)
    return model.predict(x_test), features


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data_dir, 0)
    trainval, test = split_85_15(df)
    y_test = test["isFraud"].to_numpy(dtype=np.int8)
    amounts = test["TransactionAmt"].to_numpy(dtype=float)
    fractions = [float(x) for x in args.fractions.split(",") if x.strip()]

    summaries = []
    threshold_tables = []
    for frac in fractions:
        start = int(len(trainval) * (1.0 - frac))
        train = trainval.iloc[start:].copy()
        name = f"late_window_{frac:.2f}"
        print(f"training {name}: train_rows={len(train)} rounds={args.rounds}", flush=True)
        scores, features = train_one(train, test, args)
        rows = []
        for budget in (0.01, 0.02, 0.0275, 0.03, 0.035, 0.05, 0.10):
            rows.append(
                {
                    "experiment": name,
                    "policy": f"fixed_budget_{budget:.4f}",
                    **metrics(y_test, scores, np.quantile(scores, 1 - budget), amounts),
                }
            )
        table = pd.DataFrame(rows).sort_values("f1", ascending=False)
        best = table.iloc[0].to_dict()
        summaries.append(
            {
                "experiment": name,
                "train_rows": int(len(train)),
                "rounds": int(args.rounds),
                "test_auc": float(roc_auc_score(y_test, scores)),
                "test_pr_auc": float(average_precision_score(y_test, scores)),
                "test_brier": float(brier_score_loss(y_test, scores)),
                "features": int(len(features)),
                **{f"best_{k}": v for k, v in best.items() if k != "experiment"},
            }
        )
        threshold_tables.append(table)
        test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(score=scores).to_csv(
            args.out_dir / f"{name}_test_scores.csv", index=False
        )

    comparison = pd.DataFrame(summaries).sort_values(["best_f1", "test_pr_auc"], ascending=False)
    comparison.to_csv(args.out_dir / "model_comparison.csv", index=False)
    pd.concat(threshold_tables, ignore_index=True).to_csv(args.out_dir / "threshold_results.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(comparison.to_dict(orient="records"), indent=2))
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
