#!/usr/bin/env python3
"""Train graph variants on the first 85% and evaluate the future 15%."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from run_graph_entity_experiment import (
    BASE_COMBOS,
    ENTITY_COLS,
    ROLLING_ENTITY_COLS,
    ROLLING_WINDOWS,
    UNIQUE_PAIRS,
    DEFAULT_DATA_DIR,
    EXP_DIR,
    add_composite_keys,
    add_rolling_counts,
    add_static_train_features,
    add_supervised_graph_risk,
    add_temporal_graph_features,
    encode_objects,
    load_train,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR / "graph_trainval_final")
    parser.add_argument("--rounds", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", default="row,temporal_graph")
    parser.add_argument("--scale-pos-weight", action="store_true")
    parser.add_argument("--native-categorical", action="store_true")
    return parser.parse_args()


def split_trainval_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(df) * 0.85)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def prepare(df: pd.DataFrame, variants: list[str]) -> dict[str, tuple]:
    df = add_composite_keys(df)
    if "temporal_graph" in variants:
        df = add_temporal_graph_features(df, list(ENTITY_COLS), list(UNIQUE_PAIRS))
        df = add_rolling_counts(df, list(ROLLING_ENTITY_COLS), list(ROLLING_WINDOWS))

    train, test = split_trainval_test(df)
    train, test = add_static_train_features([train, test], train)
    if "temporal_graph" in variants:
        train, test = add_supervised_graph_risk([train, test], train)
    (train, test), categorical = encode_objects([train, test], train)

    drop = {"isFraud", "TransactionID"}
    all_features = [c for c in train.columns if c not in drop]
    composite_cols = set(BASE_COMBOS).intersection(all_features)
    temporal_markers = ("_seen_count_prior", "_time_since_prev", "_unique_", "_prior_mean")
    supervised_markers = ("_fraud_rate_prior", "_fraud_count_prior")
    feature_sets = {
        "row": [
            c
            for c in all_features
            if c not in composite_cols
            and not c.endswith("_train_freq")
            and "_train_amt_" not in c
            and not c.startswith("amt_to_")
            and not any(marker in c for marker in temporal_markers + supervised_markers)
        ],
        "temporal_graph": all_features,
    }

    y_train = train["isFraud"].to_numpy(dtype=np.int8)
    y_test = test["isFraud"].to_numpy(dtype=np.int8)
    out = {}
    for variant in variants:
        features = feature_sets[variant]
        cat = [c for c in categorical if c in features]
        for part in (train, test):
            for col in features:
                if col not in cat:
                    part[col] = part[col].astype("float32")
        out[variant] = (
            train[features],
            y_train,
            test[features],
            y_test,
            features,
            cat,
            test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy(),
        )
    return out


def train_model(x_train, y_train, categorical: list[str], args: argparse.Namespace) -> lgb.Booster:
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
    cat = categorical if args.native_categorical else []
    return lgb.train(params, lgb.Dataset(x_train, label=y_train, categorical_feature=cat), args.rounds)


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float, amounts: np.ndarray) -> dict:
    pred = scores >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    captured = float(amounts[(pred == 1) & (y == 1)].sum())
    total = float(amounts[y == 1].sum())
    return {
        "threshold": float(threshold),
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "captured_amount_rate": captured / max(total, 1e-12),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate(name: str, y: np.ndarray, scores: np.ndarray, amounts: np.ndarray) -> tuple[dict, pd.DataFrame]:
    rows = []
    for budget in (0.01, 0.02, 0.03, 0.05, 0.10):
        rows.append(
            {
                "experiment": name,
                "policy": f"fixed_budget_{int(budget * 100)}pct",
                **metrics(y, scores, np.quantile(scores, 1 - budget), amounts),
            }
        )
    rows.append({"experiment": name, "policy": "static_0.50", **metrics(y, scores, 0.5, amounts)})
    thresholds = pd.DataFrame(rows).sort_values("f1", ascending=False)
    best = thresholds.iloc[0].to_dict()
    return (
        {
            "experiment": name,
            "test_auc": float(roc_auc_score(y, scores)),
            "test_pr_auc": float(average_precision_score(y, scores)),
            "test_brier": float(brier_score_loss(y, scores)),
            **{f"best_{k}": v for k, v in best.items() if k != "experiment"},
        },
        thresholds,
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    prepared = prepare(load_train(args.data_dir, 0), variants)

    summaries = []
    tables = []
    for variant, data in prepared.items():
        x_train, y_train, x_test, y_test, features, categorical, test_frame = data
        print(f"training {variant}: rows={len(x_train)} features={len(features)}", flush=True)
        model = train_model(x_train, y_train, categorical, args)
        scores = model.predict(x_test)
        amounts = test_frame["TransactionAmt"].to_numpy(dtype=float)
        summary, thresholds = evaluate(variant, y_test, scores, amounts)
        summary["features"] = len(features)
        summaries.append(summary)
        tables.append(thresholds)

        model.save_model(str(args.out_dir / f"{variant}_lightgbm.txt"))
        pd.Series(features).to_csv(args.out_dir / f"{variant}_features.csv", index=False, header=["feature"])
        test_frame.assign(score=scores).to_csv(args.out_dir / f"{variant}_test_scores.csv", index=False)

    comparison = pd.DataFrame(summaries).sort_values(["best_f1", "test_pr_auc"], ascending=False)
    comparison.to_csv(args.out_dir / "model_comparison.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(args.out_dir / "threshold_results.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(comparison.to_dict(orient="records"), indent=2))
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
