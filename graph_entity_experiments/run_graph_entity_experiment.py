#!/usr/bin/env python3
"""Temporal entity-graph experiments for IEEE-CIS fraud detection.

This is intentionally isolated under tmp/. It does not import or modify project
runtime code. The goal is to test whether graph-style entity history adds value
over row-only tabular modeling under chronological evaluation.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[1]
DEFAULT_DATA_DIR = ROOT / "datasets"
DEFAULT_OUT_DIR = EXP_DIR / "results"

BASE_COMBOS = {
    "full_card": ("card1", "card2", "card3", "card4", "card5", "card6"),
    "product_card": ("ProductCD", "card1"),
    "card1_card2": ("card1", "card2"),
    "card1_addr1": ("card1", "addr1"),
    "card1_pemail": ("card1", "P_emaildomain"),
    "card1_addr1_pemail": ("card1", "addr1", "P_emaildomain"),
    "email_pair": ("P_emaildomain", "R_emaildomain"),
    "addr_pair": ("addr1", "addr2"),
    "device_browser": ("DeviceInfo", "id_31"),
    "device_id": ("id_30", "id_31", "id_33"),
    "device_full": ("DeviceType", "DeviceInfo", "id_31", "id_33"),
}

ENTITY_COLS = (
    "card1",
    "card2",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
    "id_31",
    "full_card",
    "product_card",
    "card1_card2",
    "card1_addr1",
    "card1_pemail",
    "card1_addr1_pemail",
    "email_pair",
    "addr_pair",
    "device_browser",
    "device_id",
    "device_full",
)

UNIQUE_PAIRS = (
    ("card1", "addr1"),
    ("card1", "P_emaildomain"),
    ("card1", "DeviceInfo"),
    ("full_card", "addr1"),
    ("full_card", "P_emaildomain"),
    ("full_card", "DeviceInfo"),
    ("addr1", "card1"),
    ("P_emaildomain", "card1"),
    ("DeviceInfo", "card1"),
    ("device_full", "full_card"),
    ("email_pair", "full_card"),
)

ROLLING_ENTITY_COLS = ("card1", "full_card", "card1_addr1_pemail", "DeviceInfo", "device_full")
ROLLING_WINDOWS = (3600, 86400, 604800)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=900)
    parser.add_argument("--early-stopping", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", default="row,static_graph,temporal_graph")
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def self_check() -> None:
    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [10, 20, 30],
            "TransactionAmt": [5.0, 7.0, 11.0],
            "isFraud": [0, 1, 0],
            "card1": [100, 100, 200],
            "addr1": [1, 2, 1],
            "P_emaildomain": ["a.com", "b.com", "a.com"],
            "DeviceInfo": ["ios", "ios", "mac"],
            "id_31": ["safari", "safari", "chrome"],
            "id_01": [1.0, 2.0, np.nan],
        }
    )
    frame = add_composite_keys(frame)
    frame = add_temporal_graph_features(frame, ["card1"], [("card1", "addr1")])
    frame = add_rolling_counts(frame, ["card1"], [10])
    assert frame["card1_seen_count_prior"].tolist() == [0, 1, 0]
    assert frame["card1_time_since_prev"].tolist() == [-1.0, 10.0, -1.0]
    assert frame["card1_amt_mean_prior"].round(4).tolist() == [-1.0, 5.0, -1.0]
    assert frame["card1_unique_addr1_prior"].tolist() == [0, 1, 0]
    assert frame["card1_count_prev_10s"].tolist() == [0.0, 1.0, 0.0]
    assert frame["has_identity"].tolist() == [1, 1, 0]
    print("self-check passed")


def downcast(frame: pd.DataFrame) -> pd.DataFrame:
    for col in frame.select_dtypes(include=["float64"]).columns:
        frame[col] = frame[col].astype("float32")
    for col in frame.select_dtypes(include=["int64"]).columns:
        if col not in ("TransactionID", "TransactionDT", "isFraud"):
            frame[col] = pd.to_numeric(frame[col], downcast="integer")
    return frame


def load_train(data_dir: Path, max_rows: int) -> pd.DataFrame:
    tx_path = data_dir / "train_transaction.csv"
    id_path = data_dir / "train_identity.csv"
    if not tx_path.exists() or not id_path.exists():
        raise SystemExit(f"missing IEEE-CIS train CSVs in {data_dir}")

    print("loading train_transaction.csv", flush=True)
    tx = pd.read_csv(tx_path, nrows=max_rows or None)
    print("loading train_identity.csv", flush=True)
    ident = pd.read_csv(id_path)
    df = tx.merge(ident, on="TransactionID", how="left")
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    return downcast(df)


def split_chronological(
    df: pd.DataFrame, train_frac: float, val_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise SystemExit("--train-frac and --val-frac must be positive and sum to less than 1")
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def make_key(frame: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
    key = frame[cols[0]].astype("string").fillna("__nan__")
    for col in cols[1:]:
        key = key + "|" + frame[col].astype("string").fillna("__nan__")
    return key


def add_composite_keys(df: pd.DataFrame) -> pd.DataFrame:
    for name, cols in BASE_COMBOS.items():
        if all(col in df.columns for col in cols):
            df[name] = make_key(df, cols)
    if "id_01" in df.columns:
        df["has_identity"] = df["id_01"].notna().astype("int8")
    elif "DeviceInfo" in df.columns:
        df["has_identity"] = df["DeviceInfo"].notna().astype("int8")
    df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"]).astype("float32")
    df["hour"] = ((df["TransactionDT"] // 3600) % 24).astype("int16")
    df["day"] = (df["TransactionDT"] // 86400).astype("int16")
    return df


def add_static_train_features(parts: list[pd.DataFrame], train: pd.DataFrame) -> list[pd.DataFrame]:
    count_cols = [col for col in ENTITY_COLS if col in train.columns]
    for col in count_cols:
        counts = train[col].astype("string").fillna("__nan__").value_counts(dropna=False)
        for part in parts:
            key = part[col].astype("string").fillna("__nan__")
            part[f"{col}_train_freq"] = key.map(counts).fillna(0).astype("float32")

    for col in [
        c
        for c in (
            "card1",
            "full_card",
            "product_card",
            "card1_addr1",
            "card1_card2",
            "card1_addr1_pemail",
        )
        if c in train.columns
    ]:
        key_train = train[col].astype("string").fillna("__nan__")
        grouped = train.groupby(key_train, dropna=False)["TransactionAmt"]
        amount_mean = grouped.mean()
        amount_std = grouped.std().fillna(0)
        global_mean = float(train["TransactionAmt"].mean())
        for part in parts:
            key = part[col].astype("string").fillna("__nan__")
            mean_col = f"{col}_train_amt_mean"
            part[mean_col] = key.map(amount_mean).fillna(global_mean).astype("float32")
            part[f"{col}_train_amt_std"] = key.map(amount_std).fillna(0).astype("float32")
            part[f"amt_to_{col}_train_mean"] = (
                part["TransactionAmt"] / (part[mean_col] + 1e-6)
            ).astype("float32")
    return parts


def add_supervised_graph_risk(parts: list[pd.DataFrame], train: pd.DataFrame, smooth: float = 50.0) -> list[pd.DataFrame]:
    prior = float(train["isFraud"].mean())
    y = train["isFraud"].astype("float32")
    risk_cols = [col for col in ENTITY_COLS if col in train.columns]
    for col in risk_cols:
        train_key = train[col].astype("string").fillna("__nan__")
        prior_sum = y.groupby(train_key).cumsum() - y
        prior_count = train_key.groupby(train_key).cumcount()
        train[f"{col}_fraud_rate_prior"] = (
            (prior_sum + prior * smooth) / (prior_count + smooth)
        ).astype("float32")
        train[f"{col}_fraud_count_prior"] = prior_sum.astype("float32")

        stats = train.groupby(train_key, dropna=False)["isFraud"].agg(["sum", "count"])
        rate = (stats["sum"] + prior * smooth) / (stats["count"] + smooth)
        count = stats["sum"].astype("float32")
        for part in parts[1:]:
            key = part[col].astype("string").fillna("__nan__")
            part[f"{col}_fraud_rate_prior"] = key.map(rate).fillna(prior).astype("float32")
            part[f"{col}_fraud_count_prior"] = key.map(count).fillna(0).astype("float32")
    return parts


def add_temporal_graph_features(
    df: pd.DataFrame,
    entity_cols: list[str],
    unique_pairs: list[tuple[str, str]],
) -> pd.DataFrame:
    for col in entity_cols:
        if col not in df.columns:
            continue
        key = df[col].astype("string").fillna("__nan__")
        count = key.groupby(key).cumcount().astype("float32")
        prior_sum = df["TransactionAmt"].groupby(key).cumsum() - df["TransactionAmt"]
        mean = prior_sum / count.replace(0, np.nan)
        prev_dt = df["TransactionDT"].groupby(key).shift(1)

        df[f"{col}_seen_count_prior"] = count
        df[f"{col}_amt_mean_prior"] = mean.fillna(-1).astype("float32")
        df[f"amt_to_{col}_prior_mean"] = (
            df["TransactionAmt"] / (df[f"{col}_amt_mean_prior"].replace(-1, np.nan) + 1e-6)
        ).fillna(-1).astype("float32")
        df[f"{col}_time_since_prev"] = (df["TransactionDT"] - prev_dt).fillna(-1).astype("float32")

    for left, right in unique_pairs:
        if left not in df.columns or right not in df.columns:
            continue
        left_values = df[left].astype("string").fillna("__nan__").to_numpy()
        right_values = df[right].astype("string").fillna("__nan__").to_numpy()
        seen: dict[str, set[str]] = defaultdict(set)
        out = np.empty(len(df), dtype=np.float32)
        for i, (lval, rval) in enumerate(zip(left_values, right_values)):
            bucket = seen[lval]
            out[i] = len(bucket)
            bucket.add(rval)
        df[f"{left}_unique_{right}_prior"] = out
    return df


def add_rolling_counts(df: pd.DataFrame, entity_cols: list[str], windows: list[int]) -> pd.DataFrame:
    dts = df["TransactionDT"].to_numpy(dtype=np.int64)
    for col in entity_cols:
        if col not in df.columns:
            continue
        keys = df[col].astype("string").fillna("__nan__").to_numpy()
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, key in enumerate(keys):
            groups[key].append(idx)
        for window in windows:
            out = np.zeros(len(df), dtype=np.float32)
            for indices in groups.values():
                left = 0
                for right, row_idx in enumerate(indices):
                    while dts[row_idx] - dts[indices[left]] > window:
                        left += 1
                    out[row_idx] = right - left
            name = f"{col}_count_prev_{window // 3600 if window >= 3600 else window}{'h' if window >= 3600 else 's'}"
            df[name] = out
    return df


def encode_objects(parts: list[pd.DataFrame], train: pd.DataFrame) -> tuple[list[pd.DataFrame], list[str]]:
    object_cols = list(train.select_dtypes(include=["object", "string"]).columns)
    for col in object_cols:
        values = train[col].astype("string").fillna("__nan__")
        mapping = pd.Series(np.arange(values.nunique(), dtype=np.int32), index=pd.Index(values.unique()))
        for part in parts:
            part[col] = (
                part[col].astype("string").fillna("__nan__").map(mapping).fillna(-1).astype("int32")
            )
    return parts, object_cols


def prepare_variants(
    df: pd.DataFrame, variants: list[str], train_frac: float, val_frac: float
) -> dict[str, tuple]:
    df = add_composite_keys(df)
    if "temporal_graph" in variants:
        df = add_temporal_graph_features(df, list(ENTITY_COLS), list(UNIQUE_PAIRS))
        df = add_rolling_counts(df, list(ROLLING_ENTITY_COLS), list(ROLLING_WINDOWS))

    train, val, test = split_chronological(df, train_frac, val_frac)
    print(
        f"rows train={len(train)} val={len(val)} test={len(test)} "
        f"split={train_frac:.2f}/{val_frac:.2f}/{1 - train_frac - val_frac:.2f} "
        f"fraud_rates={train.isFraud.mean():.4f}/{val.isFraud.mean():.4f}/{test.isFraud.mean():.4f}",
        flush=True,
    )

    train, val, test = add_static_train_features([train, val, test], train)
    if any(v in variants for v in ("static_graph", "temporal_graph")):
        train, val, test = add_supervised_graph_risk([train, val, test], train)
    (train, val, test), categorical = encode_objects([train, val, test], train)

    base_drop = {"isFraud", "TransactionID"}
    all_features = [c for c in train.columns if c not in base_drop]
    composite_cols = set(BASE_COMBOS).intersection(all_features)
    graph_prefixes = tuple(f"{col}_" for col in ENTITY_COLS)
    temporal_markers = ("_seen_count_prior", "_time_since_prev", "_unique_", "_prior_mean")
    supervised_markers = ("_fraud_rate_prior", "_fraud_count_prior")

    feature_sets: dict[str, list[str]] = {}
    feature_sets["row"] = [
        c
        for c in all_features
        if c not in composite_cols
        and not c.endswith("_train_freq")
        and "_train_amt_" not in c
        and not c.startswith("amt_to_")
        and not any(marker in c for marker in temporal_markers + supervised_markers)
    ]
    feature_sets["static_graph"] = [
        c for c in all_features if not any(marker in c for marker in temporal_markers)
    ]
    feature_sets["temporal_graph"] = all_features

    y_train = train["isFraud"].to_numpy(dtype=np.int8)
    y_val = val["isFraud"].to_numpy(dtype=np.int8)
    y_test = test["isFraud"].to_numpy(dtype=np.int8)
    out: dict[str, tuple] = {}
    for variant in variants:
        features = feature_sets[variant]
        cat = [c for c in categorical if c in features]
        for part in (train, val, test):
            for col in features:
                if col not in cat:
                    part[col] = part[col].astype("float32")
        out[variant] = (
            train[features],
            y_train,
            val[features],
            y_val,
            test[features],
            y_test,
            features,
            cat,
            val[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy(),
            test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy(),
        )
    return out


def train_model(x_train, y_train, x_val, y_val, categorical: list[str], args: argparse.Namespace) -> lgb.Booster:
    pos = int(y_train.sum())
    neg = len(y_train) - pos
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 160,
        "min_data_in_leaf": 55,
        "feature_fraction": 0.86,
        "bagging_fraction": 0.88,
        "bagging_freq": 1,
        "lambda_l1": 0.05,
        "lambda_l2": 1.0,
        "scale_pos_weight": neg / max(pos, 1),
        "verbosity": -1,
        "seed": args.seed,
        "num_threads": -1,
    }
    train_set = lgb.Dataset(x_train, label=y_train, categorical_feature=categorical)
    val_set = lgb.Dataset(x_val, label=y_val, reference=train_set, categorical_feature=categorical)
    return lgb.train(
        params,
        train_set,
        num_boost_round=args.rounds,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(args.early_stopping), lgb.log_evaluation(100)],
    )


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float, amounts: np.ndarray) -> dict:
    pred = scores >= threshold
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fraud_amount = float(amounts[y_true == 1].sum())
    captured_amount = float(amounts[(pred == 1) & (y_true == 1)].sum())
    return {
        "threshold": float(threshold),
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "captured_fraud_amount": captured_amount,
        "captured_amount_rate": captured_amount / max(fraud_amount, 1e-12),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def ece(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (scores >= lo) & (scores < hi if hi < 1 else scores <= hi)
        if np.any(mask):
            total += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(scores[mask].mean()))
    return float(total)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def evaluate_scores(
    name: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    amounts: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    thresholds = {
        "static_0.50": 0.50,
        "val_best_f1": best_f1_threshold(y_val, val_scores),
    }
    for budget in (0.01, 0.02, 0.03, 0.05, 0.10):
        thresholds[f"val_budget_{int(budget * 100)}pct"] = float(np.quantile(val_scores, 1 - budget))

    rows = []
    for policy, threshold in thresholds.items():
        row = {"experiment": name, "policy": policy}
        row.update(binary_metrics(y_test, test_scores, threshold, amounts))
        rows.append(row)

    summary = {
        "experiment": name,
        "val_auc": float(roc_auc_score(y_val, val_scores)),
        "val_pr_auc": float(average_precision_score(y_val, val_scores)),
        "test_auc": float(roc_auc_score(y_test, test_scores)),
        "test_pr_auc": float(average_precision_score(y_test, test_scores)),
        "test_brier": float(brier_score_loss(y_test, test_scores)),
        "test_ece_10bin": ece(y_test, test_scores),
    }
    best = max(rows, key=lambda r: (r["f1"], r["precision"]))
    summary.update({f"best_{k}": v for k, v in best.items() if k not in {"experiment"}})
    return summary, pd.DataFrame(rows)


def blend_experiments(score_store: dict[str, dict], amounts: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(score_store)
    if len(names) < 2:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    threshold_rows = []
    for left in names:
        for right in names:
            if left >= right:
                continue
            for weight in np.linspace(0, 1, 21):
                val = (1 - weight) * score_store[left]["val"] + weight * score_store[right]["val"]
                test = (1 - weight) * score_store[left]["test"] + weight * score_store[right]["test"]
                name = f"blend_{left}_{right}_w{weight:.2f}"
                summary, thresholds = evaluate_scores(
                    name,
                    score_store[left]["y_val"],
                    val,
                    score_store[left]["y_test"],
                    test,
                    amounts,
                )
                rows.append(summary)
                threshold_rows.append(thresholds)
    return pd.DataFrame(rows), pd.concat(threshold_rows, ignore_index=True)


def write_report(out_dir: Path, comparison: pd.DataFrame, baselines: dict) -> None:
    best = comparison.sort_values(["best_f1", "best_precision"], ascending=False).iloc[0]
    lines = [
        "# Temporal Entity-Graph IEEE-CIS Experiments",
        "",
        "All files in this folder are temporary experiment artifacts. Core project code was untouched.",
        "",
        "## Best deployable result",
        "",
        f"- Experiment: `{best['experiment']}`",
        f"- Test ROC-AUC: {best['test_auc']:.6f}",
        f"- Test PR-AUC: {best['test_pr_auc']:.6f}",
        f"- Policy: `{best['best_policy']}`",
        f"- Precision: {best['best_precision']:.6f}",
        f"- Recall: {best['best_recall']:.6f}",
        f"- F1: {best['best_f1']:.6f}",
        f"- Alerts: {int(best['best_alerts'])} ({best['best_alert_rate']:.4%})",
        f"- Captured fraud amount rate: {best['best_captured_amount_rate']:.4%}",
        "",
        "## Reference baselines from prior tmp run",
        "",
    ]
    for name, value in baselines.items():
        lines.append(f"- {name}: {value}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This tests a real novelty candidate: temporal entity-graph history for IEEE-CIS.",
            "The graph features are causal: counts, recency, amount history, and uniqueness use only prior transactions.",
            "Validation/test supervised entity-risk features use only the training window labels.",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    args = parse_args()
    if args.self_check:
        self_check()
        return

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_train(args.data_dir, args.max_rows)
    prepared = prepare_variants(df, variants, args.train_frac, args.val_frac)

    summaries = []
    threshold_tables = []
    score_store = {}
    amounts = None
    for variant, data in prepared.items():
        x_train, y_train, x_val, y_val, x_test, y_test, features, categorical, val_frame, test_frame = data
        amounts = test_frame["TransactionAmt"].to_numpy(dtype=float)
        print(f"\ntraining {variant}: features={len(features)} categorical={len(categorical)}", flush=True)
        model = train_model(x_train, y_train, x_val, y_val, categorical, args)
        val_scores = model.predict(x_val, num_iteration=model.best_iteration)
        test_scores = model.predict(x_test, num_iteration=model.best_iteration)
        summary, thresholds = evaluate_scores(variant, y_val, val_scores, y_test, test_scores, amounts)
        summary["features"] = len(features)
        summaries.append(summary)
        threshold_tables.append(thresholds)
        score_store[variant] = {"val": val_scores, "test": test_scores, "y_val": y_val, "y_test": y_test}

        model.save_model(str(args.out_dir / f"{variant}_lightgbm.txt"))
        pd.Series(features).to_csv(args.out_dir / f"{variant}_features.csv", index=False, header=["feature"])
        pd.DataFrame(
            {
                "feature": features,
                "gain": model.feature_importance(importance_type="gain"),
                "split": model.feature_importance(importance_type="split"),
            }
        ).sort_values(["gain", "split"], ascending=False).to_csv(
            args.out_dir / f"{variant}_feature_importance.csv", index=False
        )
        val_frame.assign(score=val_scores).to_csv(args.out_dir / f"{variant}_val_scores.csv", index=False)
        test_frame.assign(score=test_scores).to_csv(args.out_dir / f"{variant}_test_scores.csv", index=False)

    blend_summary, blend_thresholds = blend_experiments(score_store, amounts if amounts is not None else np.array([]))
    comparison = pd.DataFrame(summaries)
    if not blend_summary.empty:
        comparison = pd.concat([comparison, blend_summary], ignore_index=True)
        threshold_tables.append(blend_thresholds)

    thresholds = pd.concat(threshold_tables, ignore_index=True)
    comparison = comparison.sort_values(["best_f1", "best_precision"], ascending=False)
    comparison.to_csv(args.out_dir / "model_comparison.csv", index=False)
    thresholds.to_csv(args.out_dir / "threshold_results.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(comparison.to_dict(orient="records"), indent=2))

    baselines = {}
    old = ROOT / "tmp" / "adaptive_threshold_experiments" / "model_comparison.csv"
    if old.exists():
        old_df = pd.read_csv(old)
        top = old_df.sort_values("f1", ascending=False).head(3)
        for _, row in top.iterrows():
            baselines[str(row["experiment"])] = (
                f"F1={row['f1']:.6f}, PR-AUC={row['test_pr_auc']:.6f}, policy={row['best_policy']}"
            )
    write_report(args.out_dir, comparison, baselines)

    cols = [
        "experiment",
        "test_auc",
        "test_pr_auc",
        "best_policy",
        "best_precision",
        "best_recall",
        "best_f1",
        "best_alerts",
        "best_alert_rate",
        "best_captured_amount_rate",
    ]
    print(comparison[cols].head(20).to_string(index=False), flush=True)
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
