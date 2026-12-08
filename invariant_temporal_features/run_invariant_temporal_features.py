#!/usr/bin/env python3
"""Invariant temporal feature selection probe for IEEE-CIS.

Isolated tmp experiment: learn feature stability from the first 85% only,
then evaluate once on the final 15%.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE_DIR = ROOT / "tmp" / "adaptive_threshold_experiments"
sys.path.insert(0, str(ADAPTIVE_DIR))

from run_full_ieee_experiment import expected_calibration_error, load_data, prepare_matrix  # noqa: E402


OUT_DIR = Path(__file__).resolve().parent
BASELINE_FINAL_F1 = 0.6432055749128919


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--top-features", type=int, default=180)
    parser.add_argument("--rounds", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-pos-weight", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def split_prefinal_final(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(df) * 0.85)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def fixed_budget_metrics(y: np.ndarray, scores: np.ndarray, budget: float = 0.03) -> dict:
    threshold = float(np.quantile(scores, 1 - budget))
    pred = scores >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "policy": f"fixed_budget_{int(budget * 100)}pct",
        "threshold": threshold,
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


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 2 or len(actual) < 2:
        return 0.0
    breaks = np.unique(np.nanpercentile(expected, np.linspace(0, 100, bins + 1)))
    if len(breaks) < 2:
        return 0.0
    exp = np.histogram(expected, bins=breaks)[0] / len(expected)
    act = np.histogram(actual, bins=breaks)[0] / len(actual)
    exp = np.where(exp == 0, 1e-4, exp)
    act = np.where(act == 0, 1e-4, act)
    return float(np.sum((act - exp) * np.log(act / exp)))


def feature_family(feature: str) -> str:
    for prefix in ("Transaction", "card", "addr", "dist", "P_email", "R_email", "Device", "Product", "hour", "day"):
        if feature.startswith(prefix):
            return prefix
    if feature[0] in {"C", "D", "M", "V"} and feature[1:2].isdigit():
        return feature[0]
    if feature.startswith("id_"):
        return "id"
    if feature.endswith("_freq"):
        return "freq"
    if feature.endswith("_te"):
        return "target_encoding"
    return "engineered"


def stability_table(x: pd.DataFrame, y: np.ndarray, windows: int) -> pd.DataFrame:
    parts = np.array_split(np.arange(len(x)), windows)
    ref = parts[0]
    rows = []
    for feature in x.columns:
        values = x[feature].to_numpy(dtype=np.float32, copy=False)
        corrs = []
        psis = []
        for idx in parts:
            xv = values[idx]
            yv = y[idx].astype(np.float32)
            finite = np.isfinite(xv)
            if finite.sum() < 20 or np.nanstd(xv[finite]) == 0 or np.std(yv) == 0:
                corr = 0.0
            else:
                corr = float(np.corrcoef(xv[finite], yv[finite])[0, 1])
                if not np.isfinite(corr):
                    corr = 0.0
            corrs.append(corr)
            if idx is not ref:
                psis.append(psi(values[ref], xv))
        abs_corrs = np.abs(corrs)
        sign_consistency = max(
            np.mean(np.array(corrs) >= 0),
            np.mean(np.array(corrs) <= 0),
        )
        mean_abs_corr = float(abs_corrs.mean())
        corr_std = float(abs_corrs.std())
        psi_mean = float(np.mean(psis)) if psis else 0.0
        stable_score = mean_abs_corr * float(sign_consistency) / (1 + corr_std + psi_mean)
        rows.append(
            {
                "feature": feature,
                "family": feature_family(feature),
                "mean_abs_corr": mean_abs_corr,
                "corr_std": corr_std,
                "sign_consistency": float(sign_consistency),
                "mean_psi_vs_first_window": psi_mean,
                "stable_score": stable_score,
                **{f"corr_window_{i + 1}": c for i, c in enumerate(corrs)},
            }
        )
    return pd.DataFrame(rows).sort_values("stable_score", ascending=False)


def train_reduced_model(
    x: pd.DataFrame, y: np.ndarray, features: list[str], rounds: int, seed: int, scale_pos_weight: bool
) -> lgb.Booster:
    pos = int(y.sum())
    neg = len(y) - pos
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
        "seed": seed,
        "num_threads": -1,
    }
    if scale_pos_weight:
        # ponytail: optional because prior final baselines show this knob can hurt fixed-budget ranking.
        params["scale_pos_weight"] = neg / max(pos, 1)
    return lgb.train(params, lgb.Dataset(x[features], label=y), num_boost_round=rounds)


def self_check() -> None:
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    assert fixed_budget_metrics(y, scores, 0.5)["f1"] == 1.0
    assert feature_family("card1_te") == "card"
    assert psi(np.array([1, 2, 3]), np.array([1, 2, 3])) == 0.0
    print("self-check passed")


def write_report(out_dir: Path, summary: dict, family: pd.DataFrame) -> None:
    metrics = summary["reduced_model"]
    lines = [
        "# Invariant Temporal Feature Selection Probe",
        "",
        "Core project code was untouched. Feature selection used only the first 85% chronological rows.",
        "",
        "## Method",
        "",
        f"- Pre-final rows were split into {summary['windows']} equal chronological environments.",
        "- Each feature got per-window signed label correlation, PSI against window 1, and a stability score:",
        "  `mean_abs_corr * sign_consistency / (1 + corr_std + mean_psi)`.",
        f"- The reduced model trained on the top {summary['selected_features']} stable features from the first 85%.",
        "- The final 15% labels were used only for the final metric.",
        "",
        "## Final 15% result",
        "",
        f"- AUC: {metrics['test_auc']:.6f}",
        f"- PR-AUC: {metrics['test_pr_auc']:.6f}",
        f"- Fixed 3% F1: {metrics['f1']:.6f}",
        f"- Precision/recall: {metrics['precision']:.6f}/{metrics['recall']:.6f}",
        f"- Alerts: {metrics['alerts']} ({metrics['alert_rate']:.4%})",
        f"- Baseline fixed 3% F1: {BASELINE_FINAL_F1:.6f}",
        f"- Delta: {metrics['f1'] - BASELINE_FINAL_F1:+.6f}",
        "",
        "## Stable families",
        "",
    ]
    for _, row in family.head(12).iterrows():
        lines.append(
            f"- {row['family']}: selected={int(row['selected'])}, "
            f"mean_score={row['mean_stable_score']:.6f}, mean_psi={row['mean_psi_vs_first_window']:.4f}"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            summary["verdict"],
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data_dir, 0)
    prefinal, final = split_prefinal_final(df)
    x_train, y_train, _, _, x_final, y_final, features, _ = prepare_matrix(prefinal, final.copy(), final.copy())

    stability = stability_table(x_train, y_train, args.windows)
    selected = stability.head(args.top_features)["feature"].tolist()

    model = train_reduced_model(x_train, y_train, selected, args.rounds, args.seed, args.scale_pos_weight)
    scores = model.predict(x_final[selected])
    metrics = fixed_budget_metrics(y_final, scores, 0.03)
    metrics.update(
        {
            "test_auc": float(roc_auc_score(y_final, scores)),
            "test_pr_auc": float(average_precision_score(y_final, scores)),
            "test_brier": float(brier_score_loss(y_final, scores)),
            "test_ece_10bin": expected_calibration_error(y_final, scores),
        }
    )

    stability["selected"] = stability["feature"].isin(selected)
    family = (
        stability.groupby("family", as_index=False)
        .agg(
            selected=("selected", "sum"),
            features=("feature", "count"),
            mean_stable_score=("stable_score", "mean"),
            mean_psi_vs_first_window=("mean_psi_vs_first_window", "mean"),
            mean_abs_corr=("mean_abs_corr", "mean"),
        )
        .sort_values(["selected", "mean_stable_score"], ascending=False)
    )

    verdict = (
        "Not publishable as a performance novelty yet: the stable-feature model did not beat the "
        "current validation-selected ensemble at the same fixed 3% alert budget. It is useful as "
        "an ablation/reporting lens for drift robustness, not as the headline method."
        if metrics["f1"] <= BASELINE_FINAL_F1
        else "Publishable candidate: it beats the current fixed-budget baseline while using final-label-safe selection."
    )
    summary = {
        "rows": {"prefinal": int(len(prefinal)), "final": int(len(final))},
        "windows": args.windows,
        "total_features": len(features),
        "selected_features": len(selected),
        "rounds": args.rounds,
        "scale_pos_weight": bool(args.scale_pos_weight),
        "baseline_fixed_3pct_f1": BASELINE_FINAL_F1,
        "reduced_model": metrics,
        "verdict": verdict,
    }

    stability.to_csv(args.out_dir / "feature_stability.csv", index=False)
    family.to_csv(args.out_dir / "family_stability.csv", index=False)
    pd.Series(selected).to_csv(args.out_dir / "selected_features.csv", index=False, header=["feature"])
    final[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].assign(score=scores).to_csv(
        args.out_dir / "reduced_model_final_scores.csv", index=False
    )
    pd.DataFrame([metrics]).to_csv(args.out_dir / "reduced_model_metrics.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    model.save_model(str(args.out_dir / "reduced_stable_lightgbm.txt"))
    write_report(args.out_dir, summary, family)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
