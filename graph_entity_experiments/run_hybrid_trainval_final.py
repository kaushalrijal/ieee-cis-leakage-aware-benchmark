#!/usr/bin/env python3
"""Train one final model with legacy strong features plus graph features."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from run_graph_entity_experiment import (
    DEFAULT_DATA_DIR,
    EXP_DIR,
    ENTITY_COLS,
    ROLLING_ENTITY_COLS,
    ROLLING_WINDOWS,
    UNIQUE_PAIRS,
    add_composite_keys,
    add_rolling_counts,
    add_static_train_features,
    add_supervised_graph_risk,
    add_temporal_graph_features,
    encode_objects,
    load_train,
)

sys.path.insert(0, str(EXP_DIR.parent / "adaptive_threshold_experiments"))
from run_full_ieee_experiment import add_train_only_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR / "hybrid_trainval_final_1200")
    parser.add_argument("--rounds", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def split_trainval_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(df) * 0.85)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float, amounts: np.ndarray) -> dict:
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
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "captured_amount_rate": float(amounts[(pred == 1) & (y == 1)].sum() / amounts[y == 1].sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_train(args.data_dir, 0)
    df = add_composite_keys(df)
    df = add_temporal_graph_features(df, list(ENTITY_COLS), list(UNIQUE_PAIRS))
    df = add_rolling_counts(df, list(ROLLING_ENTITY_COLS), list(ROLLING_WINDOWS))
    train, test = split_trainval_test(df)

    train, test = add_static_train_features([train, test], train)
    train, test = add_supervised_graph_risk([train, test], train)
    train, test = add_train_only_features([train, test], train)
    (train, test), categorical = encode_objects([train, test], train)

    features = [c for c in train.columns if c not in {"isFraud", "TransactionID"}]
    y_train = train["isFraud"].to_numpy(dtype=np.int8)
    y_test = test["isFraud"].to_numpy(dtype=np.int8)
    for frame in (train, test):
        for col in features:
            if col not in categorical:
                frame[col] = frame[col].astype("float32")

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
    print(f"training hybrid: rows={len(train)} features={len(features)}", flush=True)
    model = lgb.train(params, lgb.Dataset(train[features], label=y_train), num_boost_round=args.rounds)
    scores = model.predict(test[features])
    amounts = test["TransactionAmt"].to_numpy(dtype=float)

    rows = []
    for budget in (0.01, 0.02, 0.03, 0.05, 0.10):
        rows.append(
            {
                "policy": f"fixed_budget_{int(budget * 100)}pct",
                **metrics(y_test, scores, np.quantile(scores, 1 - budget), amounts),
            }
        )
    threshold_results = pd.DataFrame(rows).sort_values("f1", ascending=False)
    summary = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "features": int(len(features)),
        "test_auc": float(roc_auc_score(y_test, scores)),
        "test_pr_auc": float(average_precision_score(y_test, scores)),
        "test_brier": float(brier_score_loss(y_test, scores)),
        "best_budget_policy": threshold_results.iloc[0].to_dict(),
    }

    model.save_model(str(args.out_dir / "hybrid_lightgbm.txt"))
    pd.Series(features).to_csv(args.out_dir / "features.csv", index=False, header=["feature"])
    test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(score=scores).to_csv(
        args.out_dir / "test_scores.csv", index=False
    )
    threshold_results.to_csv(args.out_dir / "threshold_results.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(threshold_results.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
