#!/usr/bin/env python3
"""Unsupervised temporal domain-adaptation probe for IEEE-CIS.

This experiment is intentionally isolated under tmp/. It uses only feature
drift, not future fraud labels, to reweight older training rows toward the
future time window before fitting the fraud model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_full_ieee_experiment import load_data, prepare_matrix, split_chronological


DEFAULT_OUT = Path(__file__).resolve().parent / "domain_adapted_temporal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=["validation", "final"], default="validation")
    parser.add_argument("--rounds", type=int, default=800)
    parser.add_argument("--domain-rounds", type=int, default=350)
    parser.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--clip-low", type=float, default=0.20)
    parser.add_argument("--clip-high", type=float, default=5.00)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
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
        rows.append(
            {
                "experiment": name,
                "policy": f"fixed_budget_{budget:.4f}",
                **binary_metrics(y_true, scores, threshold),
            }
        )
    table = pd.DataFrame(rows).sort_values(["f1", "precision"], ascending=False)
    summary = {
        "experiment": name,
        "auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "best_budget_policy": table.iloc[0].to_dict(),
        "fixed_3pct_policy": table.loc[table["policy"] == "fixed_budget_0.0300"].iloc[0].to_dict(),
    }
    return summary, table


def train_domain_model(
    x_source: pd.DataFrame,
    x_target: pd.DataFrame,
    categorical: list[str],
    args: argparse.Namespace,
) -> tuple[lgb.Booster, np.ndarray, dict]:
    x_domain = pd.concat([x_source, x_target], ignore_index=True)
    y_domain = np.r_[np.zeros(len(x_source), dtype=np.int8), np.ones(len(x_target), dtype=np.int8)]
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.04,
        "num_leaves": 64,
        "min_data_in_leaf": 80,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 2.0,
        "verbosity": -1,
        "seed": args.seed,
        "num_threads": -1,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_domain, label=y_domain, categorical_feature=categorical),
        num_boost_round=args.domain_rounds,
    )
    source_prob = np.clip(model.predict(x_source), 1e-5, 1 - 1e-5)
    target_prob = np.clip(model.predict(x_target), 1e-5, 1 - 1e-5)
    prior_correction = len(x_source) / max(len(x_target), 1)
    raw_weights = (source_prob / (1 - source_prob)) * prior_correction
    clipped = np.clip(raw_weights, args.clip_low, args.clip_high)
    weights = clipped / max(float(np.mean(clipped)), 1e-12)
    info = {
        "domain_auc_train_pool": float(roc_auc_score(y_domain, model.predict(x_domain))),
        "source_domain_prob_mean": float(np.mean(source_prob)),
        "target_domain_prob_mean": float(np.mean(target_prob)),
        "raw_weight_min": float(np.min(raw_weights)),
        "raw_weight_p50": float(np.quantile(raw_weights, 0.50)),
        "raw_weight_p90": float(np.quantile(raw_weights, 0.90)),
        "raw_weight_p99": float(np.quantile(raw_weights, 0.99)),
        "raw_weight_max": float(np.max(raw_weights)),
        "weight_min": float(np.min(weights)),
        "weight_p50": float(np.quantile(weights, 0.50)),
        "weight_p90": float(np.quantile(weights, 0.90)),
        "weight_p99": float(np.quantile(weights, 0.99)),
        "weight_max": float(np.max(weights)),
    }
    return model, weights, info


def train_fraud_model(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    weights: np.ndarray,
    categorical: list[str],
    alpha: float,
    args: argparse.Namespace,
) -> lgb.Booster:
    if alpha == 0:
        sample_weight = None
    else:
        sample_weight = np.power(weights, alpha)
        sample_weight = sample_weight / max(float(np.mean(sample_weight)), 1e-12)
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
    return lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train, weight=sample_weight, categorical_feature=categorical),
        num_boost_round=args.rounds,
    )


def make_matrices(args: argparse.Namespace) -> tuple:
    df = load_data(args.data_dir, 0)
    train, val, test = split_chronological(df)
    if args.mode == "validation":
        source, target = train, val
        x_source, y_source, x_target, y_target, _, _, features, categorical = prepare_matrix(
            source.copy(), target.copy(), target.copy()
        )
        target_frame = target[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
    else:
        source = pd.concat([train, val], ignore_index=True)
        target = test
        x_source, y_source, x_target, y_target, _, _, features, categorical = prepare_matrix(
            source.copy(), target.copy(), target.copy()
        )
        target_frame = target[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
    return x_source, y_source, x_target, y_target, features, categorical, target_frame


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    alphas = [float(v.strip()) for v in args.alphas.split(",") if v.strip()]

    x_source, y_source, x_target, y_target, features, categorical, target_frame = make_matrices(args)
    _, weights, domain_info = train_domain_model(x_source, x_target, categorical, args)

    summaries = []
    threshold_tables = []
    for alpha in alphas:
        name = f"{args.mode}_domain_alpha_{alpha:.2f}"
        print(f"training {name}", flush=True)
        model = train_fraud_model(x_source, y_source, weights, categorical, alpha, args)
        scores = model.predict(x_target)
        summary, thresholds = evaluate(name, y_target, scores)
        summary["alpha"] = alpha
        summary["rounds"] = args.rounds
        summary["features"] = len(features)
        summary.update(domain_info)
        summaries.append(summary)
        threshold_tables.append(thresholds)
        target_frame.assign(score=scores).to_csv(args.out_dir / f"{name}_scores.csv", index=False)
        model.save_model(str(args.out_dir / f"{name}_lightgbm.txt"))

    comparison = pd.DataFrame(summaries).sort_values(
        [("fixed_3pct_policy", "f1") if False else "auc"], ascending=False
    )
    comparison = pd.DataFrame(summaries).sort_values(
        by=["pr_auc", "auc"], ascending=False
    )
    thresholds = pd.concat(threshold_tables, ignore_index=True)
    comparison.to_csv(args.out_dir / f"{args.mode}_comparison.csv", index=False)
    thresholds.to_csv(args.out_dir / f"{args.mode}_thresholds.csv", index=False)
    (args.out_dir / f"{args.mode}_summary.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps({"mode": args.mode, "domain": domain_info}, indent=2), flush=True)
    print(
        thresholds.sort_values(["f1", "precision"], ascending=False)
        [["experiment", "policy", "precision", "recall", "f1", "alerts", "tp", "fp", "fn"]]
        .head(20)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
