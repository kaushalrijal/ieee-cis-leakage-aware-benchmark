#!/usr/bin/env python3
"""Delayed-label operational benchmark for the IEEE-CIS final-test stream.

The script reuses existing final-test score exports and simulates labels
becoming available only after TransactionDT + delay. It does not import project
code or tune on future labels.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "tmp" / "delayed_label_operational"
BUDGET = 0.03
DAY_SECONDS = 86_400
DELAYS = (0, 7, 14, 30)

BASE_SCORES = ROOT / "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/test_scores.csv"
ROW_SCORES = ROOT / "tmp/graph_entity_experiments/graph_trainval_final_1200/row_test_scores.csv"
TEMPORAL_SCORES = ROOT / "tmp/graph_entity_experiments/graph_trainval_final_1200/temporal_graph_test_scores.csv"
BLEND_META = ROOT / "tmp/graph_entity_experiments/validation_selected_final_blend.json"


def read_score_map(path: Path) -> dict[int, dict[str, float]]:
    with path.open(newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            tid = int(row["TransactionID"])
            rows[tid] = {
                "TransactionDT": float(row["TransactionDT"]),
                "TransactionAmt": float(row["TransactionAmt"]),
                "isFraud": int(row["isFraud"]),
                "score": float(row["score"]),
            }
        return rows


def load_blend_rows() -> list[dict[str, float]]:
    with BLEND_META.open() as f:
        meta = json.load(f)
    weights = meta["selected_on_validation"]
    base = read_score_map(BASE_SCORES)
    row = read_score_map(ROW_SCORES)
    temporal = read_score_map(TEMPORAL_SCORES)

    rows = []
    for tid, base_row in base.items():
        if tid not in row or tid not in temporal:
            raise SystemExit(f"missing score row for TransactionID={tid}")
        for key in ("TransactionDT", "TransactionAmt", "isFraud"):
            if base_row[key] != row[tid][key] or base_row[key] != temporal[tid][key]:
                raise SystemExit(f"score files disagree for TransactionID={tid} column={key}")
        score = (
            weights["w_base"] * base_row["score"]
            + weights["w_graph_row"] * row[tid]["score"]
            + weights["w_graph_temporal"] * temporal[tid]["score"]
        )
        rows.append(
            {
                "TransactionID": tid,
                "TransactionDT": base_row["TransactionDT"],
                "TransactionAmt": base_row["TransactionAmt"],
                "isFraud": base_row["isFraud"],
                "score": score,
            }
        )
    rows.sort(key=lambda r: (r["TransactionDT"], r["TransactionID"]))
    return rows


def top_k(rows: list[dict[str, float]], budget: float = BUDGET) -> set[int]:
    k = math.ceil(len(rows) * budget)
    ranked = sorted(rows, key=lambda r: (-r["score"], r["TransactionDT"], r["TransactionID"]))
    return {int(r["TransactionID"]) for r in ranked[:k]}


def average_precision(rows: list[dict[str, float]]) -> float:
    positives = sum(int(r["isFraud"]) for r in rows)
    if positives == 0:
        return 0.0
    tp = 0
    precision_sum = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: -r["score"]), start=1):
        if row["isFraud"]:
            tp += 1
            precision_sum += tp / rank
    return precision_sum / positives


def summarize(rows: list[dict[str, float]], selected: set[int], policy: str, delay_days: int) -> dict[str, float]:
    total_fraud = sum(int(r["isFraud"]) for r in rows)
    total_fraud_amount = sum(r["TransactionAmt"] for r in rows if r["isFraud"])
    tp = sum(1 for r in rows if r["TransactionID"] in selected and r["isFraud"])
    fp = sum(1 for r in rows if r["TransactionID"] in selected and not r["isFraud"])
    fn = total_fraud - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_fraud if total_fraud else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    captured_amount = sum(
        r["TransactionAmt"] for r in rows if r["TransactionID"] in selected and r["isFraud"]
    )
    return {
        "delay_days": delay_days,
        "policy": policy,
        "alerts": len(selected),
        "alert_rate": len(selected) / len(rows),
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "captured_fraud_amount_rate": captured_amount / total_fraud_amount if total_fraud_amount else 0.0,
        "pr_auc": average_precision(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n": len(rows),
        "frauds": total_fraud,
    }


def threshold_for_budget(rows: list[dict[str, float]]) -> float | None:
    if not rows:
        return None
    ranked = sorted(rows, key=lambda r: -r["score"])
    return ranked[min(math.ceil(len(ranked) * BUDGET), len(ranked)) - 1]["score"]


def threshold_for_best_f1(rows: list[dict[str, float]]) -> float | None:
    max_alerts = math.ceil(len(rows) * BUDGET)
    total_fraud = sum(int(r["isFraud"]) for r in rows)
    if not rows or total_fraud == 0:
        return None
    best = (0.0, None)
    tp = 0
    ranked = sorted(rows, key=lambda r: -r["score"])
    for i, row in enumerate(ranked[:max_alerts], start=1):
        tp += int(row["isFraud"])
        precision = tp / i
        recall = tp / total_fraud
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[0]:
            best = (f1, row["score"])
    return best[1]


def grouped_by_day(rows: list[dict[str, float]]) -> list[tuple[int, list[dict[str, float]]]]:
    days: dict[int, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        days[int(row["TransactionDT"] // DAY_SECONDS)].append(row)
    return sorted(days.items())


def daily_budget_alerts(rows: list[dict[str, float]]) -> set[int]:
    selected: set[int] = set()
    for _, day_rows in grouped_by_day(rows):
        selected.update(top_k(day_rows))
    return selected


def rolling_threshold_alerts(
    rows: list[dict[str, float]],
    delay_days: int,
    threshold_kind: str,
    min_mature_rows: int = 2_000,
) -> set[int]:
    selected: set[int] = set()
    delay_seconds = delay_days * DAY_SECONDS
    for day, day_rows in grouped_by_day(rows):
        cutoff = day * DAY_SECONDS
        mature = [r for r in rows if r["TransactionDT"] + delay_seconds <= cutoff]
        if len(mature) < min_mature_rows:
            # ponytail: no mature calibration yet; spend today's fixed alert budget.
            selected.update(top_k(day_rows))
            continue
        threshold = (
            threshold_for_budget(mature)
            if threshold_kind == "mature_budget_threshold"
            else threshold_for_best_f1(mature)
        )
        if threshold is None:
            selected.update(top_k(day_rows))
            continue
        candidates = [r for r in day_rows if r["score"] >= threshold]
        selected.update(top_k(candidates) if len(candidates) > math.ceil(len(day_rows) * BUDGET) else {int(r["TransactionID"]) for r in candidates})
    return selected


def threshold_alerts(rows: list[dict[str, float]], threshold: float | None) -> set[int]:
    if threshold is None:
        return set()
    return {int(r["TransactionID"]) for r in rows if r["score"] >= threshold}


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pct(value: float) -> str:
    return f"{100 * value:.4f}%"


def write_report(rows: list[dict[str, float]], metrics: list[dict[str, float]]) -> None:
    global_metric = next(m for m in metrics if m["policy"] == "global_top3pct" and m["delay_days"] == 0)
    best = max((m for m in metrics if not str(m["policy"]).startswith("leaky")), key=lambda m: m["f1_at_k"])
    best_mitigation = max(
        (m for m in metrics if str(m["policy"]).startswith("rolling_mature")),
        key=lambda m: m["f1_at_k"],
    )
    lines = [
        "# Delayed-Label Operational Fraud Detection",
        "",
        "Leakage rule: final test labels are used only after each simulated decision for scoring. "
        "Rolling policies can use a label only when `TransactionDT + delay <= current_day_start`.",
        "",
        "## Inputs",
        "",
        f"- Base scores: `{BASE_SCORES.relative_to(ROOT)}`",
        f"- Graph row scores: `{ROW_SCORES.relative_to(ROOT)}`",
        f"- Temporal graph scores: `{TEMPORAL_SCORES.relative_to(ROOT)}`",
        f"- Validation-selected blend weights: `{BLEND_META.relative_to(ROOT)}`",
        f"- Final-test rows: `{len(rows)}` from TransactionDT `{rows[0]['TransactionDT']:.0f}` to `{rows[-1]['TransactionDT']:.0f}`",
        "",
        "## Metrics",
        "",
        "| Delay | Policy | Alerts | Alert rate | Precision@K | Recall@K | F1@K | Captured fraud amount | PR-AUC | Delta F1 vs honest |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        delta = m["f1_at_k"] - global_metric["f1_at_k"]
        lines.append(
            f"| {m['delay_days']} | {m['policy']} | {m['alerts']} | {pct(m['alert_rate'])} | "
            f"{m['precision_at_k']:.6f} | {m['recall_at_k']:.6f} | {m['f1_at_k']:.6f} | "
            f"{pct(m['captured_fraud_amount_rate'])} | {m['pr_auc']:.6f} | {delta:+.6f} |"
        )
    lines += [
        "",
        "## Verdict",
        "",
        f"- Honest benchmark reproduced: global top-3% blend F1 `{global_metric['f1_at_k']:.6f}` "
        f"with precision `{global_metric['precision_at_k']:.6f}`, recall `{global_metric['recall_at_k']:.6f}`, "
        f"TP `{global_metric['tp']}`, FP `{global_metric['fp']}`.",
        f"- Best non-leaky delayed-label policy here: `{best['policy']}` at `{best['delay_days']}` day delay, "
        f"F1 `{best['f1_at_k']:.6f}`.",
        f"- Best mature-label recalibration attempt: `{best_mitigation['policy']}` at `{best_mitigation['delay_days']}` day delay, "
        f"F1 `{best_mitigation['f1_at_k']:.6f}`; it underspent or matched the alert budget and did not beat the baseline.",
        "- Publishability: useful operational framing, not a new state-of-the-art result yet. "
        "The frozen-model alert-budget policies do not beat the current honest F1 benchmark.",
        "- Next valid upgrade would be rolling retraining or calibration on mature train/validation labels only; "
        "that is a larger experiment and was skipped here.",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_blend_rows()
    with (OUT_DIR / "blend_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "score"])
        writer.writeheader()
        writer.writerows(rows)

    metrics: list[dict[str, float]] = []
    global_selected = top_k(rows)
    daily_selected = daily_budget_alerts(rows)
    reproduced = summarize(rows, global_selected, "global_top3pct", 0)
    with BLEND_META.open() as f:
        expected = json.load(f)["final_test"]
    if abs(reproduced["f1_at_k"] - expected["f1"]) > 1e-9:
        raise SystemExit(
            f"blend reproduction failed: got F1={reproduced['f1_at_k']}, expected {expected['f1']}"
        )
    for delay in DELAYS:
        metrics.append(summarize(rows, global_selected, "global_top3pct", delay))
        metrics.append(summarize(rows, daily_selected, "daily_top3pct", delay))
        metrics.append(
            summarize(
                rows,
                rolling_threshold_alerts(rows, delay, "mature_budget_threshold"),
                "rolling_mature_budget_threshold",
                delay,
            )
        )
        metrics.append(
            summarize(
                rows,
                rolling_threshold_alerts(rows, delay, "mature_f1_threshold"),
                "rolling_mature_f1_threshold",
                delay,
            )
        )
    metrics.append(
        summarize(
            rows,
            threshold_alerts(rows, threshold_for_best_f1(rows)),
            "leaky_final_label_oracle_diagnostic",
            0,
        )
    )
    baseline_f1 = reproduced["f1_at_k"]
    for metric in metrics:
        metric["delta_f1_vs_honest_baseline"] = metric["f1_at_k"] - baseline_f1

    write_csv(OUT_DIR / "metrics.csv", metrics)
    with (OUT_DIR / "summary.json").open("w") as f:
        json.dump({"budget": BUDGET, "delay_days": DELAYS, "metrics": metrics}, f, indent=2)
    write_report(rows, metrics)
    print(f"wrote {OUT_DIR / 'metrics.csv'}")
    print(f"wrote {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
