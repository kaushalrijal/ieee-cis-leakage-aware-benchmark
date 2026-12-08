from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "performance_push_f1"
EPS = 1e-12
BUDGETS_REPORT = [0.01, 0.02, 0.03, 0.05, 0.10]
BUDGETS_SELECT = [
    0.01,
    0.015,
    0.02,
    0.0225,
    0.025,
    0.0275,
    0.03,
    0.0325,
    0.035,
    0.04,
    0.05,
    0.075,
    0.10,
]


PAIRS = {
    "base42": (
        "tmp/adaptive_threshold_experiments/full_results_strong_unweighted_seed7/val_scores.csv",
        "tmp/adaptive_threshold_experiments/temporal_trainval_final_1200/test_scores.csv",
    ),
    "graph_row42": (
        "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/row_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_1200/row_test_scores.csv",
    ),
    "graph_temporal42": (
        "tmp/graph_entity_experiments/full_results_70_15_15_round1000_row_temporal_val_export/temporal_graph_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_1200/temporal_graph_test_scores.csv",
    ),
    "graph_row7": (
        "tmp/graph_entity_experiments/full_results_70_15_15_row_seed7_800/row_val_scores.csv",
        "tmp/graph_entity_experiments/graph_trainval_final_row_seed7_800/row_test_scores.csv",
    ),
    "xgb_unweighted": (
        "tmp/adaptive_threshold_experiments/xgboost_temporal_600/validation_xgb_unweighted_scores.csv",
        "tmp/adaptive_threshold_experiments/xgboost_temporal_600/final_xgb_unweighted_scores.csv",
    ),
    "domain_alpha0": (
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_0.00_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_0.00_scores.csv",
    ),
    "domain_alpha075": (
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_0.75_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_0.75_scores.csv",
    ),
    "domain_alpha1": (
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/validation_domain_alpha_1.00_scores.csv",
        "tmp/adaptive_threshold_experiments/domain_adapted_temporal_500/final_domain_alpha_1.00_scores.csv",
    ),
}

MODEL_SETS = {
    "core3": ["base42", "graph_row42", "graph_temporal42"],
    "core_plus_row7": ["base42", "graph_row42", "graph_temporal42", "graph_row7"],
    "core_plus_xgb": ["base42", "graph_row42", "graph_temporal42", "xgb_unweighted"],
    "core_plus_domain0": ["base42", "graph_row42", "graph_temporal42", "domain_alpha0"],
    "core_plus_domain075": ["base42", "graph_row42", "graph_temporal42", "domain_alpha075"],
    "core_plus_domain1": ["base42", "graph_row42", "graph_temporal42", "domain_alpha1"],
}


def read_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    val_base: pd.DataFrame | None = None
    final_base: pd.DataFrame | None = None
    for name, (val_path, final_path) in PAIRS.items():
        val = pd.read_csv(ROOT / val_path)
        final = pd.read_csv(ROOT / final_path)
        if val_base is None:
            val_base = val[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
            final_base = final[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
        if not val_base["TransactionID"].equals(val["TransactionID"]):
            raise ValueError(f"validation row mismatch for {name}")
        if not final_base["TransactionID"].equals(final["TransactionID"]):
            raise ValueError(f"final row mismatch for {name}")
        val_base[name] = val["score"].to_numpy(float)
        final_base[name] = final["score"].to_numpy(float)
    assert val_base is not None and final_base is not None
    return val_base, final_base


def rank01(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    return ranks / max(len(x) - 1, 1)


def logit_z_fit(val: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(val, EPS, 1 - EPS)
    z = np.log(clipped / (1 - clipped))
    return float(z.mean()), float(z.std() or 1.0)


def apply_transform(
    train: pd.DataFrame, target: pd.DataFrame, names: list[str], mode: str
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in names:
        val = train[name].to_numpy(float)
        x = target[name].to_numpy(float)
        if mode == "raw":
            out[name] = x
        elif mode == "rank":
            out[name] = rank01(x)
        elif mode == "sqrt":
            out[name] = np.sqrt(np.clip(x, 0, None))
        elif mode == "logit_z":
            mean, std = logit_z_fit(val)
            clipped = np.clip(x, EPS, 1 - EPS)
            out[name] = (np.log(clipped / (1 - clipped)) - mean) / std
        elif mode == "platt":
            lr = LogisticRegression(C=1.0, max_iter=1000)
            lr.fit(val.reshape(-1, 1), train["isFraud"].to_numpy(int))
            out[name] = lr.predict_proba(x.reshape(-1, 1))[:, 1]
        elif mode == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(val, train["isFraud"].to_numpy(int))
            out[name] = iso.transform(x)
        else:
            raise ValueError(mode)
    return out


def score_from_weights(arrays: dict[str, np.ndarray], weights: tuple[float, ...], names: list[str]) -> np.ndarray:
    score = np.zeros(len(next(iter(arrays.values()))), dtype=float)
    for weight, name in zip(weights, names):
        if weight:
            score += weight * arrays[name]
    return score


def metrics_at_budget(y: np.ndarray, amount: np.ndarray, score: np.ndarray, budget: float) -> dict[str, float]:
    return metrics_for_budgets(y, amount, score, [budget])[0]


def metrics_for_budgets(
    y: np.ndarray, amount: np.ndarray, score: np.ndarray, budgets: list[float]
) -> list[dict[str, float]]:
    max_k = max(1, max(int(len(y) * budget) for budget in budgets))
    top = np.argpartition(-score, max_k - 1)[:max_k]
    order = top[np.argsort(-score[top], kind="mergesort")]
    sorted_y = y[order]
    sorted_amount = amount[order]
    cum_tp = np.cumsum(sorted_y)
    fraud_amount_at_rank = np.cumsum(sorted_amount * sorted_y)
    total_pos = int(y.sum())
    total_fraud_amount = float(amount[y == 1].sum())
    rows = []
    for budget in budgets:
        k = max(1, int(len(y) * budget))
        tp = int(cum_tp[k - 1])
        fp = int(k - tp)
        fn = int(total_pos - tp)
        tn = int(len(y) - k - fn)
        precision = tp / k
        recall = tp / total_pos
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        rows.append(
            {
                "budget": budget,
                "alerts": k,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "captured_amount_rate": float(fraud_amount_at_rank[k - 1] / total_fraud_amount),
            }
        )
    return rows


def ranking_metrics(df: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    y = df["isFraud"].to_numpy(int)
    return {
        "auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "brier": brier_score_loss(y, np.clip(score, 0, 1)),
    }


def simplex(n: int, step: float) -> list[tuple[float, ...]]:
    scale = round(1 / step)
    weights: list[tuple[float, ...]] = []
    for parts in product(range(scale + 1), repeat=n - 1):
        used = sum(parts)
        if used <= scale:
            weights.append(tuple(list(p / scale for p in parts) + [(scale - used) / scale]))
    return weights


def fixed_weights() -> list[tuple[str, list[str], tuple[float, ...]]]:
    return [
        ("current_0125_0425_045", ["base42", "graph_row42", "graph_temporal42"], (0.125, 0.425, 0.45)),
        ("rolling_avg_f1_015_05_035", ["base42", "graph_row42", "graph_temporal42"], (0.15, 0.5, 0.35)),
        ("rolling_pr_auc_03_03_04", ["base42", "graph_row42", "graph_temporal42"], (0.3, 0.3, 0.4)),
    ]


def best_over_budgets(df: pd.DataFrame, score: np.ndarray, budgets: list[float]) -> dict[str, float]:
    y = df["isFraud"].to_numpy(int)
    amount = df["TransactionAmt"].to_numpy(float)
    return max(metrics_for_budgets(y, amount, score, budgets), key=lambda row: row["f1"])


def make_row(
    selector: str,
    names: list[str],
    weights: tuple[float, ...],
    transform: str,
    val: pd.DataFrame,
    final: pd.DataFrame,
    val_score: np.ndarray,
    final_score: np.ndarray,
    selected_budget: float,
) -> dict[str, object]:
    val_budget = metrics_at_budget(
        val["isFraud"].to_numpy(int),
        val["TransactionAmt"].to_numpy(float),
        val_score,
        selected_budget,
    )
    final_budget = metrics_at_budget(
        final["isFraud"].to_numpy(int),
        final["TransactionAmt"].to_numpy(float),
        final_score,
        selected_budget,
    )
    final_rank = ranking_metrics(final, final_score)
    return {
        "selector": selector,
        "transform": transform,
        "models": "+".join(names),
        "weights_json": json.dumps({name: weight for name, weight in zip(names, weights)}),
        "selected_budget": selected_budget,
        "val_f1": val_budget["f1"],
        "val_precision": val_budget["precision"],
        "val_recall": val_budget["recall"],
        "val_tp": val_budget["tp"],
        "final_f1": final_budget["f1"],
        "final_precision": final_budget["precision"],
        "final_recall": final_budget["recall"],
        "final_tp": final_budget["tp"],
        "final_fp": final_budget["fp"],
        "final_alerts": final_budget["alerts"],
        "final_pr_auc": final_rank["pr_auc"],
        "final_auc": final_rank["auc"],
        "final_brier": final_rank["brier"],
        "final_captured_amount_rate": final_budget["captured_amount_rate"],
    }


def budget_table_for_selector(
    label: str,
    row: dict[str, object],
    val: pd.DataFrame,
    final: pd.DataFrame,
) -> pd.DataFrame:
    names = str(row["models"]).split("+")
    weights_map = json.loads(str(row["weights_json"]))
    weights = tuple(float(weights_map[name]) for name in names)
    transform = str(row["transform"])
    val_arrays = apply_transform(val, val, names, transform)
    final_arrays = apply_transform(val, final, names, transform)
    val_score = score_from_weights(val_arrays, weights, names)
    final_score = score_from_weights(final_arrays, weights, names)
    budgets = sorted(set(BUDGETS_REPORT + [float(row["selected_budget"])]))
    val_metrics = metrics_for_budgets(
        val["isFraud"].to_numpy(int),
        val["TransactionAmt"].to_numpy(float),
        val_score,
        budgets,
    )
    final_metrics = metrics_for_budgets(
        final["isFraud"].to_numpy(int),
        final["TransactionAmt"].to_numpy(float),
        final_score,
        budgets,
    )
    val_rank = ranking_metrics(val, val_score)
    final_rank = ranking_metrics(final, final_score)
    rows = []
    for val_budget, final_budget in zip(val_metrics, final_metrics):
        rows.append(
            {
                "selector_label": label,
                "selector": row["selector"],
                "transform": transform,
                "models": row["models"],
                "weights_json": row["weights_json"],
                "budget": final_budget["budget"],
                "val_precision": val_budget["precision"],
                "val_recall": val_budget["recall"],
                "val_f1": val_budget["f1"],
                "val_alerts": val_budget["alerts"],
                "val_tp": val_budget["tp"],
                "val_fp": val_budget["fp"],
                "val_pr_auc": val_rank["pr_auc"],
                "final_precision": final_budget["precision"],
                "final_recall": final_budget["recall"],
                "final_f1": final_budget["f1"],
                "final_alerts": final_budget["alerts"],
                "final_tp": final_budget["tp"],
                "final_fp": final_budget["fp"],
                "final_captured_amount_rate": final_budget["captured_amount_rate"],
                "final_pr_auc": final_rank["pr_auc"],
                "final_auc": final_rank["auc"],
            }
        )
    return pd.DataFrame(rows)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    val, final = read_pair()
    rows: list[dict[str, object]] = []
    budget_rows: list[dict[str, object]] = []

    fixed_transforms = ["raw", "rank", "sqrt", "logit_z", "platt", "isotonic"]
    grid_transforms = ["raw", "rank", "sqrt", "logit_z"]

    for label, names, weights in fixed_weights():
        for transform in fixed_transforms:
            val_arrays = apply_transform(val, val, names, transform)
            final_arrays = apply_transform(val, final, names, transform)
            val_score = score_from_weights(val_arrays, weights, names)
            final_score = score_from_weights(final_arrays, weights, names)
            for budget in BUDGETS_REPORT:
                budget_row = make_row(label, names, weights, transform, val, final, val_score, final_score, budget)
                budget_row["selector_budget_type"] = "fixed_report_budget"
                budget_rows.append(budget_row)
            selected = best_over_budgets(val, val_score, BUDGETS_SELECT)["budget"]
            rows.append(make_row(label + "_val_budget_selected", names, weights, transform, val, final, val_score, final_score, selected))

    for set_name, names in MODEL_SETS.items():
        step = 0.025 if len(names) == 3 else 0.1
        candidates = simplex(len(names), step)
        transforms = fixed_transforms if len(names) == 3 else ["raw"]
        for transform in transforms:
            val_arrays = apply_transform(val, val, names, transform)
            final_arrays = apply_transform(val, final, names, transform)
            best_fixed3 = None
            best_budget = None
            for weights in candidates:
                val_score = score_from_weights(val_arrays, weights, names)
                fixed3 = metrics_for_budgets(
                    val["isFraud"].to_numpy(int),
                    val["TransactionAmt"].to_numpy(float),
                    val_score,
                    [0.03],
                )[0]
                selected = best_over_budgets(val, val_score, BUDGETS_SELECT)
                if best_fixed3 is None or fixed3["f1"] > best_fixed3[0]["f1"]:
                    best_fixed3 = (fixed3, weights)
                if best_budget is None or selected["f1"] > best_budget[0]["f1"]:
                    best_budget = (selected, weights)
            assert best_fixed3 is not None and best_budget is not None
            for selector, budget, weights in [
                (set_name + "_best_val_f1_at_3pct", 0.03, best_fixed3[1]),
                (set_name + "_best_val_f1_budget_selected", best_budget[0]["budget"], best_budget[1]),
            ]:
                val_score = score_from_weights(val_arrays, weights, names)
                final_score = score_from_weights(final_arrays, weights, names)
                rows.append(make_row(selector, names, weights, transform, val, final, val_score, final_score, budget))

    # Diagnostic only: the final-label oracle shows remaining ranking headroom.
    names = MODEL_SETS["core3"]
    final_arrays = apply_transform(val, final, names, "raw")
    val_arrays = apply_transform(val, val, names, "raw")
    best_oracle = None
    for weights in simplex(3, 0.025):
        final_score = score_from_weights(final_arrays, weights, names)
        final_best = best_over_budgets(final, final_score, BUDGETS_SELECT)
        if best_oracle is None or final_best["f1"] > best_oracle[0]["f1"]:
            best_oracle = (final_best, weights)
    assert best_oracle is not None
    weights = best_oracle[1]
    rows.append(
        make_row(
            "oracle_final_labels_core3_budget_and_weights",
            names,
            weights,
            "raw",
            val,
            final,
            score_from_weights(val_arrays, weights, names),
            score_from_weights(final_arrays, weights, names),
            best_oracle[0]["budget"],
        )
        | {"oracle_final_label_selection": True}
    )

    rows_df = pd.DataFrame(rows).sort_values(["final_f1", "final_pr_auc"], ascending=False)
    budget_df = pd.DataFrame(budget_rows).sort_values(["selector", "transform", "selected_budget"])
    rows_df.to_csv(OUT / "selector_results.csv", index=False)
    budget_df.to_csv(OUT / "fixed_budget_report.csv", index=False)

    non_oracle = rows_df[rows_df.get("oracle_final_label_selection").fillna(False) != True]
    best_honest = non_oracle.sort_values(["val_f1", "val_precision"], ascending=False).iloc[0].to_dict()
    best_honest_fixed3 = (
        non_oracle[non_oracle["selected_budget"] == 0.03]
        .sort_values(["val_f1", "val_precision"], ascending=False)
        .iloc[0]
        .to_dict()
    )
    best_non_domain = (
        non_oracle[~non_oracle["models"].str.contains("domain", na=False)]
        .sort_values(["val_f1", "val_precision"], ascending=False)
        .iloc[0]
        .to_dict()
    )
    best_final_f1_diagnostic = non_oracle.sort_values(["final_f1", "final_pr_auc"], ascending=False).iloc[0].to_dict()
    current = rows_df[
        (rows_df["selector"] == "current_0125_0425_045_val_budget_selected")
        & (rows_df["transform"] == "raw")
    ].iloc[0].to_dict()
    fixed3 = budget_df[
        (budget_df["selector"] == "current_0125_0425_045")
        & (budget_df["transform"] == "raw")
        & (budget_df["selected_budget"] == 0.03)
    ].iloc[0].to_dict()
    summary = {
        "baseline_fixed_3pct_f1_target": 0.6432,
        "current_blend_fixed_3pct": fixed3,
        "current_blend_validation_selected_budget": current,
        "best_validation_selected_selector": best_honest,
        "best_validation_selected_fixed_3pct_selector": best_honest_fixed3,
        "best_non_domain_validation_selected_selector": best_non_domain,
        "best_final_f1_diagnostic_do_not_select_by_final": best_final_f1_diagnostic,
        "oracle_diagnostic": rows_df[rows_df.get("oracle_final_label_selection").fillna(False) == True].iloc[0].to_dict(),
        "notes": [
            "Selections use validation labels only unless oracle_final_label_selection is true.",
            "Final labels are used once for reporting.",
            "Monotonic single-score transforms cannot improve ranking alone; they are tested here only as blend inputs.",
            "Domain-adapted scores are label-safe but transductive: their source script uses the unlabeled target/final feature window for domain weights.",
        ],
    }
    pd.concat(
        [
            budget_table_for_selector("best_validation_selected", best_honest, val, final),
            budget_table_for_selector("current_fixed_3pct_blend", fixed3, val, final),
        ],
        ignore_index=True,
    ).to_csv(OUT / "best_selector_budget_metrics.csv", index=False)
    with (OUT / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    with (OUT / "summary.md").open("w") as f:
        f.write("# Performance Push F1\n\n")
        f.write("Core project code was not modified. All inputs are existing score artifacts.\n\n")
        f.write("## Best Validation-Selected Selector\n\n")
        for key in [
            "selector",
            "transform",
            "models",
            "weights_json",
            "selected_budget",
            "final_f1",
            "final_precision",
            "final_recall",
            "final_tp",
            "final_fp",
            "final_alerts",
            "final_pr_auc",
            "final_auc",
            "final_captured_amount_rate",
        ]:
            f.write(f"- {key}: {best_honest[key]}\n")
        f.write("\n## Best Validation-Selected Fixed 3% Selector\n\n")
        for key in [
            "selector",
            "transform",
            "models",
            "weights_json",
            "selected_budget",
            "val_f1",
            "final_f1",
            "final_precision",
            "final_recall",
            "final_tp",
            "final_fp",
            "final_alerts",
            "final_pr_auc",
        ]:
            f.write(f"- {key}: {best_honest_fixed3[key]}\n")
        f.write("\n## Current Blend At Fixed 3%\n\n")
        for key in ["final_f1", "final_precision", "final_recall", "final_tp", "final_fp", "final_alerts", "final_pr_auc"]:
            f.write(f"- {key}: {fixed3[key]}\n")
        f.write("\n## Final-Sorted Diagnostic\n\n")
        f.write("This row is not a deployable selector because choosing it would compare candidates on final labels.\n\n")
        for key in [
            "selector",
            "models",
            "weights_json",
            "selected_budget",
            "val_f1",
            "final_f1",
            "final_precision",
            "final_recall",
            "final_pr_auc",
        ]:
            f.write(f"- {key}: {best_final_f1_diagnostic[key]}\n")
        f.write("\n## Oracle Diagnostic\n\n")
        f.write("Final-label weight/budget selection is not deployable; it is included only as an upper-bound diagnostic.\n\n")
        oracle = summary["oracle_diagnostic"]
        for key in ["selector", "weights_json", "selected_budget", "final_f1", "final_precision", "final_recall", "final_tp", "final_fp", "final_pr_auc"]:
            f.write(f"- {key}: {oracle[key]}\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
