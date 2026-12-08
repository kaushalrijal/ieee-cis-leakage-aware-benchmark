#!/usr/bin/env python3
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "cost_sensitive_operational"
REVIEW_COST_PER_FP = 5.0
BUDGETS = (0.01, 0.02, 0.03, 0.05)
BENCHMARK_F1 = 0.6432
BENCHMARK_AMOUNT_CAPTURE = 0.4789

BLEND = ROOT / "tmp" / "graph_entity_experiments" / "validation_selected_final_blend.json"
SCORES = {
    "base": (
        ROOT / "tmp" / "adaptive_threshold_experiments" / "full_results_strong_unweighted" / "val_scores.csv",
        ROOT / "tmp" / "adaptive_threshold_experiments" / "temporal_trainval_final_1200" / "test_scores.csv",
    ),
    "graph_row": (
        ROOT / "tmp" / "graph_entity_experiments" / "full_results_70_15_15_round1000_row_temporal_val_export" / "row_val_scores.csv",
        ROOT / "tmp" / "graph_entity_experiments" / "graph_trainval_final_1200" / "row_test_scores.csv",
    ),
    "graph_temporal": (
        ROOT / "tmp" / "graph_entity_experiments" / "full_results_70_15_15_round1000_row_temporal_val_export" / "temporal_graph_val_scores.csv",
        ROOT / "tmp" / "graph_entity_experiments" / "graph_trainval_final_1200" / "temporal_graph_test_scores.csv",
    ),
}


def read_scores(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def merged(split, weights):
    names = list(SCORES)
    tables = [read_scores(SCORES[name][0 if split == "validation" else 1]) for name in names]
    rows = []
    for i, base in enumerate(tables[0]):
        tid = base["TransactionID"]
        amt = float(base["TransactionAmt"])
        label = int(float(base["isFraud"]))
        scores = {}
        for name, table in zip(names, tables):
            row = table[i]
            assert row["TransactionID"] == tid
            assert row["isFraud"] == base["isFraud"]
            assert row["TransactionAmt"] == base["TransactionAmt"]
            scores[name] = float(row["score"])
        blend = sum(weights[name] * scores[name] for name in names)
        rows.append({"id": tid, "amount": amt, "label": label, "score": blend})
    return rows


def rank_value(row, policy):
    if policy == "score":
        return row["score"]
    if policy == "score_x_amount":
        return row["score"] * row["amount"]
    if policy == "score_x_log_amount":
        return row["score"] * math.log1p(row["amount"])
    raise ValueError(policy)


def evaluate(rows, policy, budget):
    k = max(1, round(len(rows) * budget))
    selected = sorted(rows, key=lambda r: rank_value(r, policy), reverse=True)[:k]
    total_fraud = sum(r["label"] for r in rows)
    total_fraud_amount = sum(r["amount"] for r in rows if r["label"])
    tp = sum(r["label"] for r in selected)
    fp = k - tp
    captured_amount = sum(r["amount"] for r in selected if r["label"])
    precision = tp / k
    recall = tp / total_fraud
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fp_cost = fp * REVIEW_COST_PER_FP
    return {
        "policy": policy,
        "budget": budget,
        "alerts": k,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "tp": tp,
        "fp": fp,
        "captured_fraud_amount": captured_amount,
        "captured_amount_rate": captured_amount / total_fraud_amount,
        "false_positive_review_cost": fp_cost,
        "net_savings": captured_amount - fp_cost,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def markdown_table(rows, cols):
    out = ["|" + "|".join(cols) + "|", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in rows:
        out.append("|" + "|".join(fmt(row[c]) for c in cols) + "|")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selected = json.loads(BLEND.read_text())["selected_on_validation"]
    weights = {
        "base": selected["w_base"],
        "graph_row": selected["w_graph_row"],
        "graph_temporal": selected["w_graph_temporal"],
    }
    val = merged("validation", weights)
    final = merged("final", weights)
    policies = ("score", "score_x_amount", "score_x_log_amount")

    val_metrics = [evaluate(val, p, b) for b in BUDGETS for p in policies]
    final_all = [evaluate(final, p, b) for b in BUDGETS for p in policies]
    chosen = {
        str(b): max((m for m in val_metrics if m["budget"] == b), key=lambda m: m["net_savings"])["policy"]
        for b in BUDGETS
    }
    final_selected = [evaluate(final, chosen[str(b)], b) for b in BUDGETS]
    benchmark_check = next(r for r in final_all if r["budget"] == 0.03 and r["policy"] == "score")
    selected_vs_score = []
    for chosen_row in final_selected:
        score_row = next(r for r in final_all if r["budget"] == chosen_row["budget"] and r["policy"] == "score")
        selected_vs_score.append({
            "budget": chosen_row["budget"],
            "score_f1": score_row["f1_at_k"],
            "selected_f1": chosen_row["f1_at_k"],
            "score_amount_rate": score_row["captured_amount_rate"],
            "selected_amount_rate": chosen_row["captured_amount_rate"],
            "score_net_savings": score_row["net_savings"],
            "selected_net_savings": chosen_row["net_savings"],
            "net_savings_delta": chosen_row["net_savings"] - score_row["net_savings"],
        })
    final_oracle = []
    for b in BUDGETS:
        row = max((m for m in final_all if m["budget"] == b), key=lambda m: m["net_savings"])
        row = dict(row)
        row["leaky_final_label_oracle"] = True
        final_oracle.append(row)

    write_csv(OUT / "budget_metrics_validation.csv", val_metrics)
    write_csv(OUT / "budget_metrics_final_all_policies.csv", final_all)
    write_csv(OUT / "final_selected_policy_metrics.csv", final_selected)
    write_csv(OUT / "final_selected_vs_score.csv", selected_vs_score)
    write_csv(OUT / "final_oracle_leaky_diagnostic.csv", final_oracle)
    (OUT / "validation_selected_policies.json").write_text(json.dumps({
        "review_cost_per_false_positive": REVIEW_COST_PER_FP,
        "blend_weights_selected_on_validation": weights,
        "policy_selection_metric": "validation net_savings",
        "selected_policy_by_budget": chosen,
        "benchmark": {
            "fixed_3pct_f1": BENCHMARK_F1,
            "fixed_3pct_captured_amount_rate": BENCHMARK_AMOUNT_CAPTURE,
            "recomputed_score_policy_3pct": benchmark_check,
        },
    }, indent=2) + "\n")

    best_3 = next(r for r in final_selected if r["budget"] == 0.03)
    report = f"""# Cost-Sensitive Alert-Budget Optimization

Operational assumption: false-positive review cost is ${REVIEW_COST_PER_FP:.2f} per false positive. No final labels were used to choose policies.

Validation-selected policies:

{json.dumps(chosen, indent=2)}

Final one-shot metrics:

{markdown_table(final_selected, ["budget", "policy", "alerts", "precision_at_k", "recall_at_k", "f1_at_k", "captured_amount_rate", "captured_fraud_amount", "false_positive_review_cost", "net_savings"])}

Final comparison against plain score ranking:

{markdown_table(selected_vs_score, ["budget", "score_f1", "selected_f1", "score_amount_rate", "selected_amount_rate", "score_net_savings", "selected_net_savings", "net_savings_delta"])}

Benchmark comparison at 3% alert budget:

|metric|current benchmark|cost-sensitive selected|delta|
|---|---:|---:|---:|
|F1@3%|{BENCHMARK_F1:.6f}|{best_3["f1_at_k"]:.6f}|{best_3["f1_at_k"] - BENCHMARK_F1:.6f}|
|captured amount rate@3%|{BENCHMARK_AMOUNT_CAPTURE:.6f}|{best_3["captured_amount_rate"]:.6f}|{best_3["captured_amount_rate"] - BENCHMARK_AMOUNT_CAPTURE:.6f}|

Leaky diagnostic: `final_oracle_leaky_diagnostic.csv` selects policies on final labels and is not deployable evidence.
"""
    (OUT / "report.md").write_text(report)

    assert all(r["alerts"] > 0 and 0 <= r["precision_at_k"] <= 1 for r in final_selected)
    assert any(r["policy"] != "score" for r in final_selected)
    assert abs(benchmark_check["f1_at_k"] - BENCHMARK_F1) < 0.001
    assert abs(benchmark_check["captured_amount_rate"] - BENCHMARK_AMOUNT_CAPTURE) < 0.001
    print(report)


if __name__ == "__main__":
    main()
