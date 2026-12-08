#!/usr/bin/env python3
"""Temp-only explanation drift check for IEEE-CIS LightGBM artifacts."""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning


ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "tmp" / "graph_entity_experiments"
DEFAULT_MODEL_DIR = GRAPH_DIR / "full_results_70_15_15_round1000_row_temporal_val_export"
OUT_DIR = ROOT / "tmp" / "explanation_drift_monitoring"
sys.path.insert(0, str(GRAPH_DIR))

from run_graph_entity_experiment import load_train, prepare_variants  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--variants", default="row,temporal_graph")
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--contrib-trees", type=int, default=200)
    parser.add_argument("--alert-budget", type=float, default=0.03)
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def feature_family(name: str) -> str:
    if any(marker in name for marker in ("_seen_count_prior", "_time_since_prev", "_unique_", "_prior_mean", "_count_prev_")):
        return "temporal_graph"
    if any(marker in name for marker in ("_fraud_rate_prior", "_fraud_count_prior")):
        return "supervised_graph"
    if any(marker in name for marker in ("_train_freq", "_train_amt_", "amt_to_")):
        return "static_graph"
    if name.startswith(("Transaction", "hour", "day")):
        return "transaction"
    if name.startswith("card"):
        return "card"
    if name.startswith("addr"):
        return "address"
    if "email" in name:
        return "email"
    if name.startswith(("Device", "device", "id_")):
        return "device_identity"
    if name[0] in {"C", "D", "M", "V"} and name[1:].split("_", 1)[0].isdigit():
        return name[0]
    return "other"


def stable_sample(n: int, sample_size: int) -> np.ndarray:
    if n <= sample_size:
        return np.arange(n)
    return np.linspace(0, n - 1, sample_size, dtype=int)


def distribution(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=bins)
    probs = counts.astype(float) + 1e-12
    return probs / probs.sum()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    exp = distribution(expected, edges)
    act = distribution(actual, edges)
    return float(np.sum((act - exp) * np.log(act / exp)))


def family_contrib_distribution(
    model: lgb.Booster, x: pd.DataFrame, sample_size: int, contrib_trees: int
) -> tuple[pd.Series, pd.DataFrame]:
    sample = x.iloc[stable_sample(len(x), sample_size)]
    contrib = model.predict(sample, pred_contrib=True, num_iteration=contrib_trees)
    contrib = np.abs(contrib[:, :-1])
    features = list(x.columns)
    family_weight = pd.DataFrame({"feature": features, "weight": contrib.mean(axis=0)})
    family_weight["family"] = family_weight["feature"].map(feature_family)
    by_family = family_weight.groupby("family")["weight"].sum().sort_values(ascending=False)
    by_family = by_family / max(float(by_family.sum()), 1e-12)
    return by_family, family_weight.sort_values("weight", ascending=False)


def align_distribution(values: pd.Series, index: pd.Index) -> np.ndarray:
    return values.reindex(index, fill_value=0.0).to_numpy(dtype=float) + 1e-12


def precision_recall_at_budget(y: np.ndarray, scores: np.ndarray, budget: float) -> dict:
    k = max(1, int(math.ceil(len(scores) * budget)))
    top = np.argpartition(scores, -k)[-k:]
    pred = np.zeros(len(scores), dtype=bool)
    pred[top] = True
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "alerts": int(pred.sum()),
        "precision_at_budget": precision,
        "recall_at_budget": recall,
        "f1_at_budget": 2 * precision * recall / max(precision + recall, 1e-12),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def self_check() -> None:
    assert feature_family("card1_seen_count_prior") == "temporal_graph"
    assert feature_family("card1_fraud_rate_prior") == "supervised_graph"
    assert feature_family("TransactionAmt") == "transaction"
    p = np.array([0.5, 0.5])
    assert js_divergence(p, p) == 0.0
    assert precision_recall_at_budget(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.1]), 1 / 3)["tp"] == 1
    print("self-check passed")


def analyze_variant(name: str, data: tuple, args: argparse.Namespace) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    _x_train, _y_train, x_val, y_val, x_test, y_test, features, _cat, val_frame, test_frame = data
    feature_path = args.model_dir / f"{name}_features.csv"
    model_path = args.model_dir / f"{name}_lightgbm.txt"
    saved_features = pd.read_csv(feature_path)["feature"].tolist()
    if saved_features != list(features):
        raise SystemExit(f"{name}: rebuilt features do not match {feature_path}")

    model = lgb.Booster(model_file=str(model_path))
    val_score_frame = pd.read_csv(args.model_dir / f"{name}_val_scores.csv")
    test_score_frame = pd.read_csv(args.model_dir / f"{name}_test_scores.csv")
    if not val_score_frame["TransactionID"].equals(val_frame["TransactionID"].reset_index(drop=True)):
        raise SystemExit(f"{name}: validation score rows do not align")
    if not test_score_frame["TransactionID"].equals(test_frame["TransactionID"].reset_index(drop=True)):
        raise SystemExit(f"{name}: test score rows do not align")
    val_scores = val_score_frame["score"].to_numpy(float)
    test_scores = test_score_frame["score"].to_numpy(float)
    val_ref, val_feature_weights = family_contrib_distribution(model, x_val, args.sample_size, args.contrib_trees)
    family_index = val_ref.index
    score_bins = np.unique(np.quantile(val_scores, np.linspace(0, 1, 21)))
    rows: list[dict] = []
    contrib_rows = []

    for window_id, idx in enumerate(np.array_split(np.arange(len(x_test)), args.windows), start=1):
        if len(idx) == 0:
            continue
        xw = x_test.iloc[idx]
        yw = y_test[idx]
        scores = test_scores[idx]
        frame = test_frame.iloc[idx]
        contrib_dist, feature_weights = family_contrib_distribution(model, xw, args.sample_size, args.contrib_trees)
        p = align_distribution(val_ref, family_index)
        q = align_distribution(contrib_dist, family_index)
        metrics = precision_recall_at_budget(yw, scores, args.alert_budget)
        top_families = ";".join(f"{k}:{v:.3f}" for k, v in contrib_dist.head(5).items())
        rows.append(
            {
                "variant": name,
                "window": window_id,
                "rows": int(len(idx)),
                "start_dt": float(frame["TransactionDT"].min()),
                "end_dt": float(frame["TransactionDT"].max()),
                "fraud_rate": float(yw.mean()),
                "score_js_vs_validation": js_divergence(distribution(scores, score_bins), distribution(val_scores, score_bins)),
                "transaction_amt_psi_vs_validation": psi(val_frame["TransactionAmt"].to_numpy(float), frame["TransactionAmt"].to_numpy(float)),
                "explanation_family_js_vs_validation": js_divergence(p, q),
                "top_explanation_families": top_families,
                **metrics,
            }
        )
        feature_weights.assign(variant=name, window=window_id).to_csv(
            args.out_dir / f"{name}_window_{window_id}_feature_contrib.csv", index=False
        )
        contrib_rows.append(contrib_dist.rename(f"window_{window_id}"))

    val_feature_weights.assign(variant=name, window="validation").to_csv(
        args.out_dir / f"{name}_validation_feature_contrib.csv", index=False
    )
    family_table = pd.concat([val_ref.rename("validation"), *contrib_rows], axis=1).fillna(0.0)
    return rows, family_table, test_score_frame[["TransactionID", "score"]]


def write_report(out_dir: Path, windows: pd.DataFrame, baseline: dict) -> None:
    worst = windows.sort_values("explanation_family_js_vs_validation", ascending=False).head(6)
    report_cols = [
        "variant",
        "window",
        "explanation_family_js_vs_validation",
        "score_js_vs_validation",
        "transaction_amt_psi_vs_validation",
        "precision_at_budget",
        "recall_at_budget",
        "f1_at_budget",
        "top_explanation_families",
    ]
    table = worst[report_cols].to_csv(index=False).strip()
    lines = [
        "# Explanation Drift Monitoring",
        "",
        "Temp-only diagnostic experiment. Core project code was untouched.",
        "",
        "## Monitor",
        "",
        "Score = Jensen-Shannon divergence between validation and future-window mean absolute LightGBM contribution mass grouped by feature family.",
        "Contribution values are sampled and tree-capped for speed; use a larger cap for final paper tables.",
        "Per-window Precision@K/Recall@K use final future labels and are diagnostic only, not tuned.",
        "",
        "## Baseline",
        "",
        json.dumps(baseline, indent=2),
        "",
        "## Highest explanation drift windows",
        "",
        "```csv",
        table,
        "```",
        "",
        "## Read",
        "",
        "This is publishable as an observability/diagnostic lane if framed as explainability drift monitoring.",
        "It is not a score improvement: no threshold, model, or ensemble was changed.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    args = parse_args()
    if args.self_check:
        self_check()
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    # ponytail: row artifacts were trained in the row+temporal_graph prep path.
    prep_variants = sorted(set(variants + (["temporal_graph"] if "row" in variants else [])))
    df = load_train(args.data_dir, 0)
    prepared = prepare_variants(df, prep_variants, 0.70, 0.15)

    rows = []
    for name in variants:
        variant_rows, family_table, scores = analyze_variant(name, prepared[name], args)
        rows.extend(variant_rows)
        family_table.to_csv(args.out_dir / f"{name}_family_contrib_distribution.csv")
        scores.to_csv(args.out_dir / f"{name}_test_scores_rescored.csv", index=False)

    windows = pd.DataFrame(rows)
    windows.to_csv(args.out_dir / "window_monitor_metrics.csv", index=False)
    baseline_path = ROOT / "tmp" / "adaptive_threshold_experiments" / "seed_ensemble_final_probe.json"
    baseline = json.loads(baseline_path.read_text())[0]
    summary = {
        "baseline_current_best_f1_3pct": baseline,
        "variants": variants,
        "monitor": "explanation_family_js_vs_validation",
        "alert_budget": args.alert_budget,
        "contribution_tree_cap": args.contrib_trees,
        "diagnostic_final_label_metrics": True,
        "highest_explanation_drift": windows.sort_values("explanation_family_js_vs_validation", ascending=False)
        .head(5)
        .to_dict(orient="records"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_report(args.out_dir, windows, baseline)
    print(windows.sort_values(["variant", "window"]).to_string(index=False))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
