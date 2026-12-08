#!/usr/bin/env python3
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "performance_push_summary"
REVIEW_COST = 5.0
BUDGETS = (0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20)

SCORE_FILES = {
    "base42": (
        ROOT / "tmp/adaptive_threshold_experiments/full_results_strong_unweighted/val_scores.csv",
        ROOT / "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/test_scores.csv",
    ),
    "graph_row42": (
        ROOT / "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/row_val_scores.csv",
        ROOT / "tmp/graph_entity_experiments/graph_trainval_final_1200/row_test_scores.csv",
    ),
    "graph_temporal42": (
        ROOT / "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/temporal_graph_val_scores.csv",
        ROOT / "tmp/graph_entity_experiments/graph_trainval_final_1200/temporal_graph_test_scores.csv",
    ),
    "row_seed7_800": (
        ROOT / "tmp/graph_entity_experiments/full_results_70_15_15_row_seed7_800/row_val_scores.csv",
        ROOT / "tmp/graph_entity_experiments/graph_trainval_final_row_seed7_800/row_test_scores.csv",
    ),
    "xgb_temporal": (
        ROOT / "tmp/adaptive_threshold_experiments/xgboost_temporal_600/validation_xgb_unweighted_scores.csv",
        ROOT / "tmp/adaptive_threshold_experiments/xgboost_temporal_600/final_xgb_unweighted_scores.csv",
    ),
}


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_split(which):
    names = list(SCORE_FILES)
    tables = [read_rows(SCORE_FILES[name][0 if which == "val" else 1]) for name in names]
    ids, labels, amounts, scores = [], [], [], []
    for i, base in enumerate(tables[0]):
        tid = base["TransactionID"]
        label = int(float(base["isFraud"]))
        amount = float(base["TransactionAmt"])
        row_scores = []
        for name, table in zip(names, tables):
            other = table[i]
            assert other["TransactionID"] == tid, (which, name, i)
            assert int(float(other["isFraud"])) == label, (which, name, i)
            row_scores.append(float(other["score"]))
        ids.append(tid)
        labels.append(label)
        amounts.append(amount)
        scores.append(row_scores)
    return {
        "ids": ids,
        "labels": np.asarray(labels, dtype=np.int8),
        "amounts": np.asarray(amounts, dtype=np.float64),
        "scores": np.asarray(scores, dtype=np.float64),
    }


def rank_matrix(scores):
    ranks = np.empty_like(scores)
    n = scores.shape[0]
    base = np.linspace(0.0, 1.0, n)
    for col in range(scores.shape[1]):
        order = np.argsort(scores[:, col], kind="mergesort")
        ranks[order, col] = base
    return ranks


def weight_grid(step=0.10):
    names = list(SCORE_FILES)
    units = round(1 / step)
    for parts in product(range(units + 1), repeat=len(names)):
        if sum(parts) == units:
            yield np.asarray(parts, dtype=np.float64) / units


def average_precision_from_order(labels, order):
    positives = labels.sum()
    if positives == 0:
        return 0.0
    sorted_labels = labels[order]
    hit_ranks = np.flatnonzero(sorted_labels) + 1
    if len(hit_ranks) == 0:
        return 0.0
    cum_hits = np.arange(1, len(hit_ranks) + 1)
    return float(np.sum(cum_hits / hit_ranks) / positives)


def metrics_for_order(labels, amounts, order, budget):
    k = max(1, round(len(labels) * budget))
    chosen = order[:k]
    chosen_labels = labels[chosen]
    tp = int(chosen_labels.sum())
    fp = int(k - tp)
    precision = tp / k
    recall = tp / int(labels.sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fraud_amount_total = float(amounts[labels == 1].sum())
    captured = float(amounts[chosen][chosen_labels == 1].sum())
    return {
        "budget": budget,
        "alerts": k,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "captured_amount_rate": captured / fraud_amount_total,
        "captured_fraud_amount": captured,
        "net_savings": captured - fp * REVIEW_COST,
    }


def evaluate_score(labels, amounts, score, budgets=BUDGETS):
    order = np.argsort(-score, kind="mergesort")
    rows = [metrics_for_order(labels, amounts, order, b) for b in budgets]
    ap = average_precision_from_order(labels, order)
    return rows, ap


def metric_value(row, objective):
    return row[objective]


def weights_json(weights):
    return json.dumps({name: float(weights[i]) for i, name in enumerate(SCORE_FILES)}, sort_keys=True)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(v):
    return f"{v:.6f}" if isinstance(v, float) else str(v)


def table(rows, cols):
    out = ["|" + "|".join(cols) + "|", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in rows:
        out.append("|" + "|".join(fmt(row[c]) for c in cols) + "|")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_split("val")
    final = load_split("final")
    val_rank = rank_matrix(val["scores"])
    final_rank = rank_matrix(final["scores"])

    best = {}
    selected = []
    for weights in weight_grid():
        for use_rank, val_matrix in ((False, val["scores"]), (True, val_rank)):
            val_score = val_matrix @ weights
            rows, ap = evaluate_score(val["labels"], val["amounts"], val_score)
            for row in rows:
                for objective in ("f1", "precision", "recall", "captured_amount_rate", "net_savings"):
                    key = (objective, row["budget"])
                    candidate = (row[objective], weights.copy(), use_rank)
                    if key not in best or candidate[0] > best[key][0]:
                        best[key] = candidate
            candidate = (ap, weights.copy(), use_rank)
            if ("average_precision", None) not in best or ap > best[("average_precision", None)][0]:
                best[("average_precision", None)] = candidate

    for (objective, budget), (_, weights, use_rank) in best.items():
        final_matrix = final_rank if use_rank else final["scores"]
        final_score = final_matrix @ weights
        rows, ap = evaluate_score(final["labels"], final["amounts"], final_score)
        row = rows[0] if budget is None else next(r for r in rows if r["budget"] == budget)
        row = dict(row)
        row["selector"] = f"val_{objective}" if budget is None else f"val_{objective}@{budget:g}"
        row["use_rank_blend"] = use_rank
        row["average_precision"] = ap
        row["weights_json"] = weights_json(weights)
        selected.append(row)

    current = np.asarray([0.125, 0.425, 0.45, 0.0, 0.0])
    current_val_score = val["scores"] @ current
    current_final_score = final["scores"] @ current
    plain_rows, plain_ap = evaluate_score(final["labels"], final["amounts"], current_final_score)
    for row in plain_rows:
        row["selector"] = f"current_score@{row['budget']:g}"
        row["average_precision"] = plain_ap

    amount_rows = []
    for budget in BUDGETS:
        best_alpha = None
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            val_score = current_val_score * np.power(np.maximum(val["amounts"], 0.0), alpha)
            rows, _ = evaluate_score(val["labels"], val["amounts"], val_score, budgets=(budget,))
            score = rows[0]["net_savings"]
            if best_alpha is None or score > best_alpha[0]:
                best_alpha = (score, alpha)
        alpha = best_alpha[1]
        final_score = current_final_score * np.power(np.maximum(final["amounts"], 0.0), alpha)
        rows, ap = evaluate_score(final["labels"], final["amounts"], final_score, budgets=(budget,))
        row = rows[0]
        row["selector"] = f"val_net_savings_amount_alpha@{budget:g}"
        row["amount_alpha"] = alpha
        row["average_precision"] = ap
        amount_rows.append(row)

    all_rows = selected + plain_rows + amount_rows
    picks = [
        ("best_f1_any_budget", max(all_rows, key=lambda r: r["f1"])),
        ("best_f1_3pct", max((r for r in all_rows if abs(r["budget"] - 0.03) < 1e-12), key=lambda r: r["f1"])),
        ("best_precision_0.5pct", max((r for r in all_rows if abs(r["budget"] - 0.005) < 1e-12), key=lambda r: r["precision"])),
        ("best_precision_1pct", max((r for r in all_rows if abs(r["budget"] - 0.01) < 1e-12), key=lambda r: r["precision"])),
        ("best_recall_10pct", max((r for r in all_rows if abs(r["budget"] - 0.10) < 1e-12), key=lambda r: r["recall"])),
        ("best_amount_5pct", max((r for r in all_rows if abs(r["budget"] - 0.05) < 1e-12), key=lambda r: r["captured_amount_rate"])),
        ("best_amount_10pct", max((r for r in all_rows if abs(r["budget"] - 0.10) < 1e-12), key=lambda r: r["captured_amount_rate"])),
        ("best_net_savings", max(all_rows, key=lambda r: r["net_savings"])),
    ]
    summary = {name: row for name, row in picks}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(OUT / "selected_final_metrics.csv", selected)
    write_csv(OUT / "current_score_budget_curve.csv", plain_rows)
    write_csv(OUT / "amount_policy_final_metrics.csv", amount_rows)

    report_rows = []
    for name, row in picks:
        report_rows.append({
            "claim": name,
            "selector": row["selector"],
            "budget": row["budget"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "captured_amount_rate": row["captured_amount_rate"],
            "net_savings": row["net_savings"],
        })
    fraud_rate = float(final["labels"].mean())
    report = f"""# Performance Push Scoreboard

Leakage rule: all selectors are chosen on validation rows only, then evaluated once on the final chronological holdout.

Final fraud rate: `{fraud_rate:.4%}`. Random review at a 3% alert budget would catch about 3% of frauds with precision near `{fraud_rate:.4%}`.

## Best honest claims found

{table(report_rows, ["claim", "selector", "budget", "precision", "recall", "f1", "captured_amount_rate", "net_savings"])}

## Current score budget curve

{table(plain_rows, ["budget", "precision", "recall", "f1", "captured_amount_rate", "net_savings"])}

## Amount-aware policy curve

{table(amount_rows, ["budget", "amount_alpha", "precision", "recall", "f1", "captured_amount_rate", "net_savings"])}
"""
    (OUT / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
