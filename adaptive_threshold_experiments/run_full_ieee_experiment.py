#!/usr/bin/env python3
"""Full IEEE-CIS adaptive-threshold experiment.

This stays outside the project core. It downloads/uses Kaggle IEEE-CIS data,
trains a LightGBM model on a chronological split, learns thresholds only from
validation, and evaluates static plus adaptive policies on the future test cut.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score


EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data" / "ieee-fraud-detection"
OUT_DIR = EXP_DIR / "full_results"
REQUIRED = ("train_transaction.csv", "train_identity.csv")
DRIFT_FEATURES = ("TransactionAmt", "card1", "card1_freq", "C1", "C13", "D1", "D15")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--download", action="store_true", help="Use Kaggle CLI if files are missing.")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional chronological row cap for smoke tests.")
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument("--rounds", type=int, default=1800)
    parser.add_argument("--early-stopping", type=int, default=100)
    parser.add_argument("--block-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-scale-pos-weight", action="store_true")
    parser.add_argument("--native-categorical", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_dataset(data_dir: Path, download: bool) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / name).exists() for name in REQUIRED):
        return
    for archive in data_dir.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
    if all((data_dir / name).exists() for name in REQUIRED):
        return
    if not download:
        missing = [name for name in REQUIRED if not (data_dir / name).exists()]
        raise SystemExit(f"missing dataset files in {data_dir}: {missing}; rerun with --download after Kaggle auth")

    run_cmd(
        [
            str(EXP_DIR / ".venv" / "bin" / "kaggle"),
            "competitions",
            "download",
            "-c",
            "ieee-fraud-detection",
            "-p",
            str(data_dir),
        ],
        EXP_DIR.parents[1],
    )
    for archive in data_dir.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
    if not all((data_dir / name).exists() for name in REQUIRED):
        raise SystemExit("download finished, but required train CSVs were not extracted")


def downcast(frame: pd.DataFrame) -> pd.DataFrame:
    for col in frame.select_dtypes(include=["float64"]).columns:
        frame[col] = frame[col].astype("float32")
    for col in frame.select_dtypes(include=["int64"]).columns:
        if col not in ("TransactionID", "TransactionDT", "isFraud"):
            frame[col] = pd.to_numeric(frame[col], downcast="integer")
    return frame


def load_data(data_dir: Path, max_rows: int) -> pd.DataFrame:
    print("loading train_transaction.csv", flush=True)
    tx = pd.read_csv(data_dir / "train_transaction.csv")
    print("loading train_identity.csv", flush=True)
    ident = pd.read_csv(data_dir / "train_identity.csv")
    df = tx.merge(ident, on="TransactionID", how="left")
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    if max_rows:
        df = df.iloc[:max_rows].copy()
    return downcast(df)


def split_chronological(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def split_random(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val, test = train_test_split(df, test_size=0.15, stratify=df["isFraud"], random_state=seed)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85, stratify=train_val["isFraud"], random_state=seed)
    return (
        train.sort_values("TransactionDT").copy(),
        val.sort_values("TransactionDT").copy(),
        test.sort_values("TransactionDT").copy(),
    )


def add_train_only_features(parts: list[pd.DataFrame], train: pd.DataFrame) -> list[pd.DataFrame]:
    def key(frame: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
        out = frame[cols[0]].astype("string").fillna("nan")
        for col in cols[1:]:
            out = out + "_" + frame[col].astype("string").fillna("nan")
        return out

    combo_defs = {
        "card1_card2": ("card1", "card2"),
        "card1_addr1": ("card1", "addr1"),
        "card1_card2_addr1": ("card1", "card2", "addr1"),
        "uid": ("card1", "addr1", "P_emaildomain"),
    }
    for part in parts:
        part["TransactionAmt_log"] = np.log1p(part["TransactionAmt"]).astype("float32")
        part["TransactionAmt_cents"] = ((part["TransactionAmt"] * 1000) % 1000).round().astype("float32")
        part["hour"] = ((part["TransactionDT"] // 3600) % 24).astype("int16")
        part["day"] = (part["TransactionDT"] // 86400).astype("int16")
        for col in ("P_emaildomain", "R_emaildomain"):
            if col in part:
                part[f"{col}_root"] = part[col].astype("string").str.rsplit(".", n=1).str[0].fillna("nan")
        for name, cols in combo_defs.items():
            if all(col in part for col in cols):
                part[name] = key(part, cols)

    count_cols = [
        c
        for c in (
            "card1",
            "card2",
            "card3",
            "card5",
            "addr1",
            "addr2",
            "P_emaildomain",
            "R_emaildomain",
            "card1_card2",
            "card1_addr1",
            "card1_card2_addr1",
            "uid",
            "DeviceInfo",
            "id_31",
        )
        if c in train
    ]
    for col in count_cols:
        counts = train[col].astype("string").fillna("__nan__").value_counts(dropna=False)
        for part in parts:
            key = part[col].astype("string").fillna("__nan__")
            part[f"{col}_freq"] = key.map(counts).fillna(0).astype("float32")

    for col in [c for c in ("card1", "card1_addr1", "card1_card2_addr1", "uid") if c in train]:
        grouped = train.groupby(train[col].astype("string").fillna("__nan__"), dropna=False)["TransactionAmt"]
        amt_mean = grouped.mean()
        amt_std = grouped.std().fillna(0)
        global_amt = float(train["TransactionAmt"].mean())
        for part in parts:
            values = part[col].astype("string").fillna("__nan__")
            mean_col = f"{col}_amt_mean"
            std_col = f"{col}_amt_std"
            part[mean_col] = values.map(amt_mean).fillna(global_amt).astype("float32")
            part[std_col] = values.map(amt_std).fillna(0).astype("float32")
            part[f"amt_to_{col}_mean"] = (part["TransactionAmt"] / (part[mean_col] + 1e-6)).astype("float32")

    prior = float(train["isFraud"].mean())
    smooth = 40.0
    target_cols = [
        c
        for c in (
            "card1",
            "card2",
            "addr1",
            "P_emaildomain",
            "R_emaildomain",
            "card1_card2",
            "card1_addr1",
            "card1_card2_addr1",
            "uid",
            "DeviceInfo",
            "id_31",
        )
        if c in train
    ]
    y = train["isFraud"].astype("float32")
    for col in target_cols:
        train_key = train[col].astype("string").fillna("__nan__")
        train[f"{col}_te"] = (
            (y.groupby(train_key).cumsum() - y + prior * smooth)
            / (train_key.groupby(train_key).cumcount() + smooth)
        ).astype("float32")
        stats = train.groupby(train_key, dropna=False)["isFraud"].agg(["sum", "count"])
        mapping = (stats["sum"] + prior * smooth) / (stats["count"] + smooth)
        for part in parts[1:]:
            part_key = part[col].astype("string").fillna("__nan__")
            part[f"{col}_te"] = part_key.map(mapping).fillna(prior).astype("float32")
    return parts


def encode_objects(parts: list[pd.DataFrame], train: pd.DataFrame) -> tuple[list[pd.DataFrame], list[str]]:
    object_cols = list(train.select_dtypes(include=["object", "string"]).columns)
    for col in object_cols:
        values = train[col].astype("string").fillna("__nan__")
        mapping = pd.Series(np.arange(values.nunique(), dtype=np.int32), index=pd.Index(values.unique()))
        for part in parts:
            part[col] = (
                part[col]
                .astype("string")
                .fillna("__nan__")
                .map(mapping)
                .fillna(-1)
                .astype("int32")
            )
    return parts, object_cols


def prepare_matrix(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> tuple:
    train, val, test = add_train_only_features([train, val, test], train)
    (train, val, test), categorical_features = encode_objects([train, val, test], train)
    drop_cols = ["isFraud", "TransactionID"]
    features = [c for c in train.columns if c not in drop_cols]
    y_train = train["isFraud"].to_numpy(dtype=np.int8)
    y_val = val["isFraud"].to_numpy(dtype=np.int8)
    y_test = test["isFraud"].to_numpy(dtype=np.int8)
    for part in (train, val, test):
        for col in features:
            if col not in categorical_features:
                part[col] = part[col].astype("float32")
    x_train = train[features]
    x_val = val[features]
    x_test = test[features]
    return x_train, y_train, x_val, y_val, x_test, y_test, features, categorical_features


def train_model(x_train, y_train, x_val, y_val, categorical_features, args):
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
    if not args.no_scale_pos_weight:
        params["scale_pos_weight"] = neg / max(pos, 1)
    categorical = categorical_features if args.native_categorical else []
    train_set = lgb.Dataset(x_train, label=y_train, categorical_feature=categorical)
    val_set = lgb.Dataset(x_val, label=y_val, reference=train_set, categorical_feature=categorical)
    return lgb.train(
        params,
        train_set,
        num_boost_round=args.rounds,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(args.early_stopping), lgb.log_evaluation(50)],
    )


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    return {
        "threshold": float(threshold),
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (scores >= lo) & (scores < hi if hi < 1.0 else scores <= hi)
        if np.any(mask):
            total += mask.mean() * abs(float(y_true[mask].mean()) - float(scores[mask].mean()))
    return float(total)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def best_fpr_threshold(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 2001)))
    best = candidates[-1]
    best_recall = -1.0
    for threshold in candidates:
        metrics = binary_metrics(y_true, scores, float(threshold))
        if metrics["fpr"] <= max_fpr and metrics["recall"] > best_recall:
            best = threshold
            best_recall = metrics["recall"]
    return float(best)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 2 or len(actual) < 2:
        return 0.0
    breaks = np.unique(np.percentile(expected, np.linspace(0, 100, bins + 1)))
    if len(breaks) < 2:
        return 0.0
    exp = np.histogram(expected, bins=breaks)[0] / len(expected)
    act = np.histogram(actual, bins=breaks)[0] / len(actual)
    exp = np.where(exp == 0, 1e-4, exp)
    act = np.where(act == 0, 1e-4, act)
    return float(np.sum((act - exp) * np.log(act / exp)))


def drift_score(reference: pd.DataFrame, block: pd.DataFrame) -> float:
    scores = []
    for col in DRIFT_FEATURES:
        if col in reference and col in block:
            scores.append(psi(reference[col].to_numpy(dtype=float), block[col].to_numpy(dtype=float)))
    return float(np.mean(scores)) if scores else 0.0


def adaptive_block_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    test_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    base_threshold: float,
    block_size: int,
) -> dict:
    pred = np.zeros(len(scores), dtype=bool)
    block_rows = []
    for start in range(0, len(scores), block_size):
        end = min(start + block_size, len(scores))
        drift = drift_score(train_frame, test_frame.iloc[start:end])
        threshold = base_threshold
        if drift > 0.25:
            threshold *= 0.75
        elif drift > 0.10:
            threshold *= 0.88
        pred[start:end] = scores[start:end] >= threshold
        block_rows.append({"start": start, "end": end, "drift": drift, "threshold": float(threshold)})

    metrics = binary_metrics(y_true, pred.astype(float), 0.5)
    metrics["threshold"] = None
    metrics["mean_block_drift"] = float(np.mean([row["drift"] for row in block_rows]))
    metrics["blocks"] = block_rows
    return metrics


def double_count_drift_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    test_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    base_threshold: float,
    block_size: int,
) -> dict:
    pred = np.zeros(len(scores), dtype=bool)
    block_rows = []
    for start in range(0, len(scores), block_size):
        end = min(start + block_size, len(scores))
        drift = drift_score(train_frame, test_frame.iloc[start:end])
        threshold = base_threshold
        if drift > 0.25:
            threshold *= 0.75
        elif drift > 0.10:
            threshold *= 0.88
        risk = scores[start:end] + 0.20 * drift
        pred[start:end] = risk >= threshold
        block_rows.append({"start": start, "end": end, "drift": drift, "threshold": float(threshold)})

    metrics = binary_metrics(y_true, pred.astype(float), 0.5)
    metrics["threshold"] = None
    metrics["mean_block_drift"] = float(np.mean([row["drift"] for row in block_rows]))
    metrics["blocks"] = block_rows
    return metrics


def previous_window_budget_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    val_scores: np.ndarray,
    budget: float,
    block_size: int,
) -> dict:
    pred = np.zeros(len(scores), dtype=bool)
    previous_scores = val_scores
    thresholds = []
    for start in range(0, len(scores), block_size):
        end = min(start + block_size, len(scores))
        threshold = float(np.quantile(previous_scores, 1 - budget))
        pred[start:end] = scores[start:end] >= threshold
        thresholds.append(threshold)
        previous_scores = scores[start:end]
    metrics = binary_metrics(y_true, pred.astype(float), 0.5)
    metrics["threshold"] = None
    metrics["mean_threshold"] = float(np.mean(thresholds))
    return metrics


def evaluate(y_val, val_scores, y_test, test_scores, train_frame, test_frame, args) -> tuple[pd.DataFrame, dict]:
    thresholds = {
        "static_0.50": 0.50,
        "static_0.10": 0.10,
        "static_0.08": 0.08,
        "val_best_f1": best_f1_threshold(y_val, val_scores),
        "val_fpr_1pct": best_fpr_threshold(y_val, val_scores, 0.01),
    }
    for budget in (0.01, 0.02, 0.05, 0.10):
        thresholds[f"val_budget_{int(budget * 100)}pct"] = float(np.quantile(val_scores, 1 - budget))

    rows = []
    for name, threshold in thresholds.items():
        row = {"policy": name}
        row.update(binary_metrics(y_test, test_scores, threshold))
        rows.append(row)

    adaptive = {"policy": "drift_threshold_from_val_best_f1"}
    adaptive.update(
        adaptive_block_metrics(y_test, test_scores, test_frame, train_frame, thresholds["val_best_f1"], args.block_size)
    )
    rows.append(adaptive)

    current_style = {"policy": "double_count_drift_failure_baseline"}
    current_style.update(
        double_count_drift_metrics(y_test, test_scores, test_frame, train_frame, thresholds["val_best_f1"], args.block_size)
    )
    rows.append(current_style)

    for budget in (0.02, 0.05, 0.10):
        row = {"policy": f"previous_window_budget_{int(budget * 100)}pct"}
        row.update(previous_window_budget_metrics(y_test, test_scores, val_scores, budget, args.block_size))
        rows.append(row)

    summary = {
        "val_auc": float(roc_auc_score(y_val, val_scores)),
        "val_average_precision": float(average_precision_score(y_val, val_scores)),
        "val_brier": float(brier_score_loss(y_val, val_scores)),
        "val_ece_10bin": expected_calibration_error(y_val, val_scores),
        "test_auc": float(roc_auc_score(y_test, test_scores)),
        "test_average_precision": float(average_precision_score(y_test, test_scores)),
        "test_brier": float(brier_score_loss(y_test, test_scores)),
        "test_ece_10bin": expected_calibration_error(y_test, test_scores),
        "thresholds_from_validation": thresholds,
    }
    return pd.DataFrame(rows), summary


def main() -> None:
    args = parse_args()
    ensure_dataset(args.data_dir, args.download)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data_dir, args.max_rows)
    train, val, test = split_chronological(df) if args.split == "temporal" else split_random(df, args.seed)
    print(f"rows train={len(train)} val={len(val)} test={len(test)}", flush=True)
    print(f"fraud rates train={train.isFraud.mean():.4f} val={val.isFraud.mean():.4f} test={test.isFraud.mean():.4f}", flush=True)

    x_train, y_train, x_val, y_val, x_test, y_test, features, categorical_features = prepare_matrix(train, val, test)
    model = train_model(x_train, y_train, x_val, y_val, categorical_features, args)
    val_scores = model.predict(x_val, num_iteration=model.best_iteration)
    test_scores = model.predict(x_test, num_iteration=model.best_iteration)

    results, summary = evaluate(y_val, val_scores, y_test, test_scores, train, test, args)
    results.to_csv(args.out_dir / "threshold_results.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    model.save_model(str(args.out_dir / "lightgbm_temporal.txt"))
    pd.Series(features).to_csv(args.out_dir / "features.csv", index=False, header=["feature"])
    pd.Series(categorical_features).to_csv(args.out_dir / "categorical_features.csv", index=False, header=["feature"])
    val[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(score=val_scores).to_csv(
        args.out_dir / "val_scores.csv", index=False
    )
    test[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(score=test_scores).to_csv(
        args.out_dir / "test_scores.csv", index=False
    )

    display_cols = ["policy", "threshold", "alert_rate", "precision", "recall", "f1", "fpr", "tp", "fp", "fn"]
    print(json.dumps(summary, indent=2), flush=True)
    print(results[display_cols].sort_values(["f1", "precision"], ascending=False).to_string(index=False), flush=True)
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"command failed with exit code {exc.returncode}") from exc
