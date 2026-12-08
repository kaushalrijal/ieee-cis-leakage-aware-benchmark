#!/usr/bin/env python3
"""Streaming alert-rate sweep over local bootstrap data."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP = ROOT / "src" / "data" / "bootstrap_data.csv"
MODEL = ROOT / "src" / "api" / "models" / "fraud_model_SMOTE.joblib"
REFERENCE = ROOT / "src" / "api" / "models" / "reference_distribution.pkl"
DRIFT_FEATURES = ["TransactionAmt", "card1_freq", "amt_to_mean", "dist1_log", "C1", "C13", "D1", "D15"]


def psi(expected, actual, bins=10):
    breakpoints = np.unique(np.percentile(expected, np.arange(bins + 1) / bins * 100))
    if len(breakpoints) < 2:
        return 0.0
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]
    expected_perc = np.where(expected_counts / len(expected) == 0, 0.0001, expected_counts / len(expected))
    actual_perc = np.where(actual_counts / len(actual) == 0, 0.0001, actual_counts / len(actual))
    return float(np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc)))


def drift_score(frame, reference):
    scores = [psi(reference[col], frame[col].to_numpy()) for col in DRIFT_FEATURES if col in frame and col in reference]
    return float(np.mean(scores)) if scores else 0.0


def threshold_v1(drift):
    if drift > 0.25:
        return 0.06
    if drift > 0.10:
        return 0.07
    return 0.08


def threshold_alert_budget(scores, rate=0.10):
    return float(np.quantile(scores, 1 - rate))


def main():
    df = pd.read_csv(BOOTSTRAP)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    model = joblib.load(MODEL)
    reference = joblib.load(REFERENCE)
    feature_names = model.feature_name() if hasattr(model, "feature_name") else list(df.columns)
    scores = np.asarray(model.predict(df[feature_names]), dtype=float)

    print("end,n,drift,static_008_rate,drift_only_t,drift_only_rate,budget10_t,budget10_rate")
    for end in range(100, len(df) + 1, 100):
        window = df.iloc[:end]
        window_scores = scores[:end]
        drift = drift_score(window, reference)
        drift_t = threshold_v1(drift)
        budget_t = threshold_alert_budget(window_scores, 0.10)
        print(
            f"{end},{end},{drift:.6f},"
            f"{100 * np.mean(window_scores > 0.08):.2f},"
            f"{drift_t:.3f},{100 * np.mean(window_scores > drift_t):.2f},"
            f"{budget_t:.6f},{100 * np.mean(window_scores > budget_t):.2f}"
        )


if __name__ == "__main__":
    main()
