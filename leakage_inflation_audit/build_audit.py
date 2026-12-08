#!/usr/bin/env python3
"""Build the leakage inflation audit from existing experiment artifacts."""

from __future__ import annotations

import json
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "leakage_inflation_audit"


def fixed_budget(y: np.ndarray, scores: np.ndarray, budget: float = 0.03) -> dict:
    threshold = float(np.quantile(scores, 1 - budget))
    return metrics(y, scores, threshold)


def oracle_best_threshold(y: np.ndarray, scores: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    idx = int(np.nanargmax(f1[:-1]))
    return metrics(y, scores, float(thresholds[idx]))


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "threshold": threshold,
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def load_blend_scores() -> tuple[np.ndarray, np.ndarray]:
    base = pd.read_csv(
        ROOT / "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/test_scores.csv",
        usecols=["TransactionID", "isFraud", "score"],
    ).rename(columns={"score": "base"})
    row = pd.read_csv(
        ROOT / "tmp/graph_entity_experiments/graph_trainval_final_1200/row_test_scores.csv",
        usecols=["TransactionID", "score"],
    ).rename(columns={"score": "graph_row"})
    temporal = pd.read_csv(
        ROOT / "tmp/graph_entity_experiments/graph_trainval_final_1200/temporal_graph_test_scores.csv",
        usecols=["TransactionID", "score"],
    ).rename(columns={"score": "graph_temporal"})
    df = base.merge(row, on="TransactionID").merge(temporal, on="TransactionID")
    scores = 0.125 * df["base"] + 0.425 * df["graph_row"] + 0.45 * df["graph_temporal"]
    return df["isFraud"].to_numpy(dtype=np.int8), scores.to_numpy(dtype=float)


def load_random_scores() -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(
        ROOT / "tmp/adaptive_threshold_experiments/full_results_random_strong/test_scores.csv",
        usecols=["isFraud", "score"],
    )
    return df["isFraud"].to_numpy(dtype=np.int8), df["score"].to_numpy(dtype=float)


def row(name: str, group: str, protocol: str, source: str, y: np.ndarray, scores: np.ndarray, fixed: dict, notes: str) -> dict:
    return {
        "group": group,
        "name": name,
        "protocol": protocol,
        "policy": "fixed_3pct",
        "alert_rate": fixed["alert_rate"],
        "precision": fixed["precision"],
        "recall": fixed["recall"],
        "f1": fixed["f1"],
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "source": source,
        "notes": notes,
    }


def add_artifact_row(rows: list[dict], name: str, group: str, protocol: str, source: str, metrics_row: dict, notes: str) -> None:
    rows.append(
        {
            "group": group,
            "name": name,
            "protocol": protocol,
            "policy": metrics_row.get("policy", "fixed_3pct"),
            "alert_rate": metrics_row["alert_rate"],
            "precision": metrics_row["precision"],
            "recall": metrics_row["recall"],
            "f1": metrics_row["f1"],
            "roc_auc": metrics_row.get("auc") or metrics_row.get("test_auc"),
            "pr_auc": metrics_row.get("pr_auc") or metrics_row.get("test_pr_auc") or metrics_row.get("test_average_precision"),
            "source": source,
            "notes": notes,
        }
    )


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    def fmt(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row_data in df[columns].iterrows():
        lines.append("| " + " | ".join(fmt(row_data[col]) for col in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    y_blend, blend_scores = load_blend_scores()
    fixed_blend = fixed_budget(y_blend, blend_scores)
    oracle_threshold = oracle_best_threshold(y_blend, blend_scores)

    rolling = json.loads((ROOT / "tmp/graph_entity_experiments/rolling_origin_blend_selection.json").read_text())
    honest_selected = next(r for r in rolling["final_rows"] if r["experiment"] == "selected_by_70_15_only")
    oracle_weights = next(r for r in rolling["final_rows"] if r["experiment"] == "oracle_final_same_grid")
    honest_selected["alert_rate"] = honest_selected["alerts"] / len(y_blend)
    oracle_weights["alert_rate"] = oracle_weights["alerts"] / len(y_blend)
    add_artifact_row(
        rows,
        "temporal entity-graph blend",
        "honest deployable",
        "chronological train/validation selection, final 15% future holdout",
        "tmp/graph_entity_experiments/rolling_origin_blend_selection.json",
        {**honest_selected, "policy": "fixed_3pct"},
        "weights selected before final test; this is the main defensible deployment row",
    )

    base = json.loads((ROOT / "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/summary.json").read_text())
    add_artifact_row(
        rows,
        "temporal strong tabular",
        "honest deployable",
        "chronological first 85% train, final 15% future holdout",
        "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/summary.json",
        {**base["best_budget_policy"], "test_auc": base["test_auc"], "test_average_precision": base["test_average_precision"]},
        "strong non-graph baseline at the same alert budget",
    )

    y_random, random_scores = load_random_scores()
    rows.append(
        row(
            "random split strong benchmark",
            "inflated / not deployable",
            "stratified random train/validation/test split",
            "tmp/adaptive_threshold_experiments/full_results_random_strong/test_scores.csv",
            y_random,
            random_scores,
            fixed_budget(y_random, random_scores),
            "common paper protocol; mixes future and past, so not comparable to deployment",
        )
    )

    domain = pd.read_csv(ROOT / "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_comparison.csv")
    domain_row = domain.sort_values("pr_auc", ascending=False).iloc[0].to_dict()
    add_artifact_row(
        rows,
        "future-feature domain reweighting",
        "inflated / not deployable",
        "temporal labels, but final future feature distribution used for fitting weights",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_comparison.csv",
        {**literal_eval(domain_row["fixed_3pct_policy"]), "auc": domain_row["auc"], "pr_auc": domain_row["pr_auc"]},
        "transductive future-fit control; it does not beat the honest graph blend",
    )

    add_artifact_row(
        rows,
        "oracle final weight grid",
        "oracle only",
        "same final holdout, but blend weights selected on final labels",
        "tmp/graph_entity_experiments/rolling_origin_blend_selection.json",
        {**oracle_weights, "policy": "fixed_3pct"},
        "label leakage upper bound for weight selection at the same alert budget",
    )
    rows.append(
        {
            "group": "oracle only",
            "name": "oracle final threshold",
            "protocol": "same final holdout, but threshold selected on final labels",
            "policy": "best_final_f1",
            "alert_rate": oracle_threshold["alert_rate"],
            "precision": oracle_threshold["precision"],
            "recall": oracle_threshold["recall"],
            "f1": oracle_threshold["f1"],
            "roc_auc": float(roc_auc_score(y_blend, blend_scores)),
            "pr_auc": float(average_precision_score(y_blend, blend_scores)),
            "source": "recomputed from temporal_trainval_final_1200 + graph_trainval_final_1200 score CSVs",
            "notes": "final-label threshold tuning adds only a small F1 lift",
        }
    )
    rows.append(
        {
            "group": "inflated / not deployable",
            "name": "legacy notebook future-fit/random validation",
            "protocol": "notebook train_test_split with transformer-style encoders/aggregates",
            "policy": "not reported at 3pct",
            "alert_rate": np.nan,
            "precision": 0.96,
            "recall": 0.73,
            "f1": 0.83,
            "roc_auc": 0.9718,
            "pr_auc": np.nan,
            "source": "notebooks/Improved_Model_Prabin.ipynb",
            "notes": "reported validation classification output; useful as leakage-risk evidence, not as a deployable result",
        }
    )

    df = pd.DataFrame(rows)
    honest_best = df[df["group"] == "honest deployable"]["f1"].max()
    df["f1_delta_vs_honest_best"] = df["f1"] - honest_best
    ordered = pd.concat(
        [
            df[df["group"] == "honest deployable"],
            df[df["group"] == "inflated / not deployable"],
            df[df["group"] == "oracle only"],
        ],
        ignore_index=True,
    )
    ordered.to_csv(OUT / "evidence_table.csv", index=False)

    md = [
        "# Leakage Inflation Audit / Reproducibility Benchmark",
        "",
        "Core project code was not modified. This table is built from existing temp experiment artifacts plus cheap score-file recomputation.",
        "",
        markdown_table(
            ordered,
            [
                "group",
                "name",
                "policy",
                "alert_rate",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "f1_delta_vs_honest_best",
                "protocol",
            ],
        ),
        "",
        "## Defensible Claim",
        "",
        (
            "The honest publishable lane is a reproducibility benchmark: IEEE-CIS fraud detection should be reported "
            "under chronological, leakage-safe, fixed-alert-budget evaluation. The deployable graph blend reaches "
            f"F1 {honest_best:.4f} at a 3% alert budget, while the random-split benchmark reaches "
            f"F1 {df.loc[df['name'] == 'random split strong benchmark', 'f1'].iloc[0]:.4f}. "
            "That gap is evidence of leakage/evaluation inflation, not a deployable model improvement."
        ),
        "",
        "## Commands",
        "",
        "```bash",
        "tmp/adaptive_threshold_experiments/.venv/bin/python tmp/leakage_inflation_audit/build_audit.py",
        "```",
    ]
    (OUT / "audit_report.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
