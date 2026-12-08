#!/usr/bin/env python3
import bisect
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "performance_push_value"
BASE_REVIEW_COST = 5.0
BUDGETS = (0.01, 0.02, 0.03, 0.05, 0.10)
FP_COSTS = (0.0, 1.0, 5.0, 10.0, 25.0, 50.0)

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


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def blend_rows(split, weights):
    names = list(SCORES)
    tables = [read_rows(SCORES[name][0 if split == "validation" else 1]) for name in names]
    rows = []
    for i, base in enumerate(tables[0]):
        score_parts = {}
        for name, table in zip(names, tables):
            row = table[i]
            assert row["TransactionID"] == base["TransactionID"]
            assert row["isFraud"] == base["isFraud"]
            assert row["TransactionAmt"] == base["TransactionAmt"]
            score_parts[name] = float(row["score"])
        rows.append({
            "id": base["TransactionID"],
            "dt": float(base["TransactionDT"]),
            "amount": float(base["TransactionAmt"]),
            "label": int(float(base["isFraud"])),
            "score": sum(weights[name] * score_parts[name] for name in names),
        })
    return rows


def quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))]


def fit_calibrator(rows, bins=30):
    ordered = sorted(rows, key=lambda r: r["score"])
    blocks = []
    step = math.ceil(len(ordered) / bins)
    for start in range(0, len(ordered), step):
        chunk = ordered[start:start + step]
        positives = sum(r["label"] for r in chunk)
        blocks.append({"hi": chunk[-1]["score"], "n": len(chunk), "pos": positives})

    # ponytail: tiny isotonic calibrator; replace with sklearn CalibratedClassifierCV if this becomes model training code.
    merged = []
    for block in blocks:
        merged.append(block)
        while len(merged) > 1:
            a, b = merged[-2], merged[-1]
            if a["pos"] / a["n"] <= b["pos"] / b["n"]:
                break
            merged[-2:] = [{
                "hi": b["hi"],
                "n": a["n"] + b["n"],
                "pos": a["pos"] + b["pos"],
            }]
    return [(b["hi"], (b["pos"] + 0.5) / (b["n"] + 1.0)) for b in merged]


def add_calibrated_scores(rows, calibrator):
    cutoffs = [c for c, _ in calibrator]
    rates = [r for _, r in calibrator]
    for row in rows:
        row["cal_score"] = rates[min(bisect.bisect_left(cutoffs, row["score"]), len(rates) - 1)]


def score_value(row, name):
    amount = row["amount"]
    score = row["score"]
    cal = row["cal_score"]
    if name == "score":
        return score
    if name == "score_x_amount":
        return score * amount
    if name == "score_x_log_amount":
        return score * math.log1p(amount)
    if name == "score_x_sqrt_amount":
        return score * math.sqrt(max(amount, 0.0))
    if name == "cal_score":
        return cal
    if name == "cal_score_x_amount":
        return cal * amount
    if name == "cal_score_x_log_amount":
        return cal * math.log1p(amount)
    if name == "cal_score_x_sqrt_amount":
        return cal * math.sqrt(max(amount, 0.0))
    raise ValueError(name)


def select_rows(rows, policy, budget, params):
    k = max(1, round(len(rows) * budget))
    if policy.startswith("highrisk_q"):
        floor = params[policy]
        return sorted(
            rows,
            key=lambda r: (r["score"] >= floor, r["score"] * r["amount"] if r["score"] >= floor else r["score"]),
            reverse=True,
        )[:k]
    if policy.startswith("two_stage_score_value_"):
        frac = float(policy.rsplit("_", 1)[-1]) / 100.0
        first_n = min(k, round(k * frac))
        first = sorted(rows, key=lambda r: r["score"], reverse=True)[:first_n]
        used = {id(r) for r in first}
        rest = sorted((r for r in rows if id(r) not in used), key=lambda r: score_value(r, "score_x_amount"), reverse=True)
        return first + rest[:k - first_n]
    return sorted(rows, key=lambda r: score_value(r, policy), reverse=True)[:k]


def evaluate(rows, policy, budget, review_cost, params):
    selected = select_rows(rows, policy, budget, params)
    total_fraud = sum(r["label"] for r in rows)
    total_fraud_amount = sum(r["amount"] for r in rows if r["label"])
    tp = sum(r["label"] for r in selected)
    fp = len(selected) - tp
    captured = sum(r["amount"] for r in selected if r["label"])
    precision = tp / len(selected)
    recall = tp / total_fraud
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fp_cost = fp * review_cost
    return {
        "policy": policy,
        "budget": budget,
        "alerts": len(selected),
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "tp": tp,
        "fp": fp,
        "captured_fraud_amount": captured,
        "captured_amount_rate": captured / total_fraud_amount,
        "review_cost_per_fp": review_cost,
        "false_positive_review_cost": fp_cost,
        "net_savings": captured - fp_cost,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows, cols):
    def fmt(v):
        return f"{v:.6f}" if isinstance(v, float) else str(v)
    out = ["|" + "|".join(cols) + "|", "|" + "|".join(["---"] * len(cols)) + "|"]
    out.extend("|" + "|".join(fmt(row[c]) for c in cols) + "|" for row in rows)
    return "\n".join(out)


def aggregate_by_policy(rows, prefix):
    totals = {}
    for row in rows:
        item = totals.setdefault(row["policy"], {
            "policy": row["policy"],
            f"{prefix}_net_savings_sum": 0.0,
            f"{prefix}_captured_amount_rate_avg": 0.0,
            f"{prefix}_f1_avg": 0.0,
            "budgets_count": 0,
        })
        item[f"{prefix}_net_savings_sum"] += row["net_savings"]
        item[f"{prefix}_captured_amount_rate_avg"] += row["captured_amount_rate"]
        item[f"{prefix}_f1_avg"] += row["f1_at_k"]
        item["budgets_count"] += 1
    for item in totals.values():
        n = item["budgets_count"]
        item[f"{prefix}_captured_amount_rate_avg"] /= n
        item[f"{prefix}_f1_avg"] /= n
    return sorted(totals.values(), key=lambda r: r[f"{prefix}_net_savings_sum"], reverse=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selected_blend = json.loads(BLEND.read_text())["selected_on_validation"]
    weights = {
        "base": selected_blend["w_base"],
        "graph_row": selected_blend["w_graph_row"],
        "graph_temporal": selected_blend["w_graph_temporal"],
    }
    val = blend_rows("validation", weights)
    final = blend_rows("final", weights)
    calibrator = fit_calibrator(val)
    add_calibrated_scores(val, calibrator)
    add_calibrated_scores(final, calibrator)

    params = {f"highrisk_q{int(q * 100)}": quantile([r["score"] for r in val], q) for q in (0.80, 0.90, 0.95, 0.97)}
    policies = (
        "score",
        "score_x_amount",
        "score_x_log_amount",
        "score_x_sqrt_amount",
        "cal_score",
        "cal_score_x_amount",
        "cal_score_x_log_amount",
        "cal_score_x_sqrt_amount",
        *params.keys(),
        "two_stage_score_value_25",
        "two_stage_score_value_50",
        "two_stage_score_value_75",
    )

    val_metrics = [evaluate(val, p, b, BASE_REVIEW_COST, params) for b in BUDGETS for p in policies]
    final_all = [evaluate(final, p, b, BASE_REVIEW_COST, params) for b in BUDGETS for p in policies]
    chosen = {
        str(b): max((m for m in val_metrics if m["budget"] == b), key=lambda m: m["net_savings"])["policy"]
        for b in BUDGETS
    }
    val_agg = aggregate_by_policy(val_metrics, "validation")
    final_agg = aggregate_by_policy(final_all, "final")
    single_policy = val_agg[0]["policy"]
    final_single = [evaluate(final, single_policy, b, BASE_REVIEW_COST, params) for b in BUDGETS]
    final_single_vs_score = []
    for row in final_single:
        score_row = next(m for m in final_all if m["budget"] == row["budget"] and m["policy"] == "score")
        final_single_vs_score.append({
            "budget": row["budget"],
            "policy": row["policy"],
            "score_precision": score_row["precision_at_k"],
            "policy_precision": row["precision_at_k"],
            "score_recall": score_row["recall_at_k"],
            "policy_recall": row["recall_at_k"],
            "score_f1": score_row["f1_at_k"],
            "policy_f1": row["f1_at_k"],
            "score_amount_rate": score_row["captured_amount_rate"],
            "policy_amount_rate": row["captured_amount_rate"],
            "score_net_savings": score_row["net_savings"],
            "policy_net_savings": row["net_savings"],
            "net_savings_delta": row["net_savings"] - score_row["net_savings"],
        })
    final_selected = [evaluate(final, chosen[str(b)], b, BASE_REVIEW_COST, params) for b in BUDGETS]
    final_vs_score = []
    for row in final_selected:
        score_row = next(m for m in final_all if m["budget"] == row["budget"] and m["policy"] == "score")
        final_vs_score.append({
            "budget": row["budget"],
            "selected_policy": row["policy"],
            "score_precision": score_row["precision_at_k"],
            "selected_precision": row["precision_at_k"],
            "score_recall": score_row["recall_at_k"],
            "selected_recall": row["recall_at_k"],
            "score_f1": score_row["f1_at_k"],
            "selected_f1": row["f1_at_k"],
            "score_amount_rate": score_row["captured_amount_rate"],
            "selected_amount_rate": row["captured_amount_rate"],
            "score_net_savings": score_row["net_savings"],
            "selected_net_savings": row["net_savings"],
            "net_savings_delta": row["net_savings"] - score_row["net_savings"],
        })

    sensitivity = []
    for cost in FP_COSTS:
        cost_val = [evaluate(val, p, b, cost, params) for b in BUDGETS for p in policies]
        for budget in BUDGETS:
            policy = max((m for m in cost_val if m["budget"] == budget), key=lambda m: m["net_savings"])["policy"]
            row = evaluate(final, policy, budget, cost, params)
            row["selected_on"] = "validation_net_savings"
            sensitivity.append(row)

    oracle = []
    for budget in BUDGETS:
        row = max((m for m in final_all if m["budget"] == budget), key=lambda m: m["net_savings"])
        row = dict(row)
        row["leaky_final_label_oracle"] = True
        oracle.append(row)

    write_csv(OUT / "budget_metrics_validation.csv", val_metrics)
    write_csv(OUT / "budget_metrics_final_all_policies.csv", final_all)
    write_csv(OUT / "policy_validation_aggregate.csv", val_agg)
    write_csv(OUT / "policy_final_aggregate_diagnostic.csv", final_agg)
    write_csv(OUT / "final_single_policy_metrics.csv", final_single)
    write_csv(OUT / "final_single_policy_vs_score.csv", final_single_vs_score)
    write_csv(OUT / "final_selected_policy_metrics.csv", final_selected)
    write_csv(OUT / "final_selected_vs_score.csv", final_vs_score)
    write_csv(OUT / "fp_review_cost_sensitivity.csv", sensitivity)
    write_csv(OUT / "final_label_oracle_diagnostic.csv", oracle)
    (OUT / "policy_selection.json").write_text(json.dumps({
        "policy_selection": "validation net savings only",
        "final_labels_used_for_selection": False,
        "review_cost_per_false_positive": BASE_REVIEW_COST,
        "budgets": BUDGETS,
        "blend_weights_selected_before_this_sweep": weights,
        "calibrator": {
            "fit": "validation labels only",
            "method": "30-bin monotonic empirical probability with 0.5 additive smoothing",
            "bins": calibrator,
        },
        "high_risk_score_floors_from_validation": params,
        "single_policy_selected_across_budgets": single_policy,
        "selected_policy_by_budget": chosen,
    }, indent=2) + "\n")

    best3 = next(r for r in final_selected if r["budget"] == 0.03)
    score3 = next(r for r in final_all if r["budget"] == 0.03 and r["policy"] == "score")
    amount3 = next(r for r in final_all if r["budget"] == 0.03 and r["policy"] == "score_x_amount")
    report = f"""# Fraud-Dollar Policy Sweep

Selection rule: choose the alert-ranking policy on validation net savings only, then report one untouched final slice. Base review cost is ${BASE_REVIEW_COST:.2f} per false positive.

Best honest single policy across all budgets: `{single_policy}`.

Final `{single_policy}` metrics:

{markdown(final_single, ["budget", "policy", "alerts", "precision_at_k", "recall_at_k", "f1_at_k", "captured_amount_rate", "captured_fraud_amount", "false_positive_review_cost", "net_savings"])}

Final `{single_policy}` versus plain score ranking:

{markdown(final_single_vs_score, ["budget", "policy", "score_precision", "policy_precision", "score_recall", "policy_recall", "score_f1", "policy_f1", "score_amount_rate", "policy_amount_rate", "score_net_savings", "policy_net_savings", "net_savings_delta"])}

Per-budget selected policies:

{json.dumps(chosen, indent=2)}

Final per-budget selected-policy metrics:

{markdown(final_selected, ["budget", "policy", "alerts", "precision_at_k", "recall_at_k", "f1_at_k", "captured_amount_rate", "captured_fraud_amount", "false_positive_review_cost", "net_savings"])}

Final selected policy versus plain score ranking:

{markdown(final_vs_score, ["budget", "selected_policy", "score_precision", "selected_precision", "score_recall", "selected_recall", "score_f1", "selected_f1", "score_amount_rate", "selected_amount_rate", "score_net_savings", "selected_net_savings", "net_savings_delta"])}

Key 3% check:

|policy|precision|recall|f1|captured_amount_rate|net_savings|
|---|---:|---:|---:|---:|---:|
|plain score|{score3["precision_at_k"]:.6f}|{score3["recall_at_k"]:.6f}|{score3["f1_at_k"]:.6f}|{score3["captured_amount_rate"]:.6f}|{score3["net_savings"]:.3f}|
|score x amount|{amount3["precision_at_k"]:.6f}|{amount3["recall_at_k"]:.6f}|{amount3["f1_at_k"]:.6f}|{amount3["captured_amount_rate"]:.6f}|{amount3["net_savings"]:.3f}|
|selected|{best3["precision_at_k"]:.6f}|{best3["recall_at_k"]:.6f}|{best3["f1_at_k"]:.6f}|{best3["captured_amount_rate"]:.6f}|{best3["net_savings"]:.3f}|

Diagnostic only: `final_label_oracle_diagnostic.csv` picks the best policy on final labels and is not deployable evidence.
"""
    (OUT / "report.md").write_text(report)

    assert abs(score3["captured_amount_rate"] - 0.4789) < 0.001
    assert abs(amount3["captured_amount_rate"] - 0.6282) < 0.001
    assert best3["policy"] == chosen["0.03"]
    print(report)


if __name__ == "__main__":
    main()
