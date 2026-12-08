#!/usr/bin/env python3
"""Score local bootstrap data and compare threshold alert rates."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP = ROOT / "src" / "data" / "bootstrap_data.csv"
MODEL = ROOT / "src" / "api" / "models" / "fraud_model_SMOTE.joblib"
REFERENCE = ROOT / "src" / "api" / "models" / "reference_distribution.pkl"
DRIFT_FEATURES = [
    "TransactionAmt",
    "card1_freq",
    "amt_to_mean",
    "dist1_log",
    "C1",
    "C13",
    "D1",
    "D15",
]


def psi(expected, actual, bins=10):
    breakpoints = np.percentile(expected, np.arange(bins + 1) / bins * 100)
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]
    expected_perc = expected_counts / len(expected)
    actual_perc = actual_counts / len(actual)
    expected_perc = np.where(expected_perc == 0, 0.0001, expected_perc)
    actual_perc = np.where(actual_perc == 0, 0.0001, actual_perc)
    return float(np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc)))


def drift_score(frame):
    reference = joblib.load(REFERENCE)
    scores = []
    for col in DRIFT_FEATURES:
        if col in frame and col in reference:
            scores.append(psi(reference[col], frame[col].to_numpy()))
    return float(np.mean(scores)) if scores else 0.0


def current_threshold(drift, shap):
    threshold = 0.08
    if drift > 0.10:
        threshold -= 0.01
    if drift > 0.25:
        threshold -= 0.02
    if shap > 10:
        threshold -= 0.01
    if shap > 20:
        threshold -= 0.02
    return max(threshold, 0.03)


def current_risk(score, drift, shap):
    return score + 0.20 * drift + 0.005 * shap


def drift_only_threshold(drift):
    if drift > 0.25:
        return 0.06
    if drift > 0.10:
        return 0.07
    return 0.08


def alert_rate(mask):
    return 100 * float(np.mean(mask))


def main():
    df = pd.read_csv(BOOTSTRAP)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    model = joblib.load(MODEL)

    feature_names = model.feature_name() if hasattr(model, "feature_name") else None
    if feature_names:
        missing = [col for col in feature_names if col not in df.columns]
        extra = [col for col in df.columns if col not in feature_names]
        if missing:
            raise SystemExit(f"missing model features: {missing[:10]}")
        df_for_model = df[feature_names]
    else:
        extra = []
        df_for_model = df

    scores = np.asarray(model.predict(df_for_model), dtype=float)
    drift = drift_score(df)
    drift_t = drift_only_threshold(drift)

    print(f"rows={len(df)}")
    print(f"model={MODEL.name}")
    print(f"features={len(df_for_model.columns)} extra_bootstrap_cols={len(extra)}")
    print(f"score_min={scores.min():.6f} p50={np.quantile(scores, .50):.6f} p90={np.quantile(scores, .90):.6f} p95={np.quantile(scores, .95):.6f} p99={np.quantile(scores, .99):.6f} max={scores.max():.6f}")
    print(f"window_drift={drift:.6f} drift_only_threshold={drift_t:.3f}")
    print()
    print("policy,threshold_or_shap,alert_rate_percent,alerts")
    for threshold in [0.5, 0.1, 0.08, 0.07, 0.06, drift_t]:
        mask = scores > threshold
        print(f"static,{threshold:.3f},{alert_rate(mask):.2f},{int(mask.sum())}")
    for shap in [0, 5, 11, 21]:
        threshold = current_threshold(drift, shap)
        risk = current_risk(scores, drift, shap)
        mask = risk > threshold
        print(f"current_risk_shap,{shap},{alert_rate(mask):.2f},{int(mask.sum())}")


if __name__ == "__main__":
    main()
