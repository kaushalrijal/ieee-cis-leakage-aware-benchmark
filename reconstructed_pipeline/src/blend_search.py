"""The recovered constrained 0.025 simplex and validation-only selection."""

from __future__ import annotations

import json
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .evaluate import budget_count

STEP = 0.025
UNITS = 40
COMPONENTS = ("base", "graph_row", "graph_temporal", "domain075", "domain100")
EXPECTED_CANDIDATES = 4279


def candidate_weights() -> Iterator[tuple[str, dict[str, float]]]:
    """Exact recovered generator: 2 reference blends + 4,277 local candidates."""
    yield "current", {"base": 0.125, "graph_row": 0.425, "graph_temporal": 0.45}
    yield "challenge_best", {"graph_row": 0.4, "graph_temporal": 0.3, "domain075": 0.3}

    seen: set[tuple[int, int, int, int, int]] = set()
    for base_units in range(0, 7):
        for graph_row_units in range(10, 23):
            for graph_temporal_units in range(6, 19):
                for domain075_units in range(6, 19):
                    domain100_units = (
                        40
                        - base_units
                        - graph_row_units
                        - graph_temporal_units
                        - domain075_units
                    )
                    if not 0 <= domain100_units <= 6:
                        continue
                    parts = (
                        base_units,
                        graph_row_units,
                        graph_temporal_units,
                        domain075_units,
                        domain100_units,
                    )
                    if parts in seen:
                        continue
                    seen.add(parts)
                    names = COMPONENTS
                    yield "local_" + "_".join(str(p) for p in parts), {
                        name: units / UNITS
                        for name, units in zip(names, parts)
                        if units
                    }


def assert_candidate_count(expected: int = EXPECTED_CANDIDATES) -> int:
    count = sum(1 for _ in candidate_weights())
    if count != expected:
        raise AssertionError(f"candidate count {count} != expected {expected}")
    return count


def get_weights(name: str) -> dict[str, float]:
    for candidate, weights in candidate_weights():
        if candidate == name:
            return dict(weights)
    raise KeyError(name)


def blend_score(
    frame: pd.DataFrame, weights: dict[str, float], components: tuple[str, ...] = COMPONENTS
) -> np.ndarray:
    missing = [name for name in weights if name not in frame.columns]
    if missing:
        raise KeyError(f"missing blend components: {missing}")
    out = np.zeros(len(frame), dtype=float)
    for name, weight in weights.items():
        out += float(weight) * frame[name].to_numpy(dtype=float)
    return out


def _fast_budget_metrics(
    y: np.ndarray,
    amounts: np.ndarray,
    scores: np.ndarray,
    budget: float,
    convention: str,
    review_cost: float,
) -> dict[str, float]:
    n = len(scores)
    k = budget_count(n, budget, convention)
    if k == 0:
        return {
            "alerts": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "captured_amount_rate": 0.0,
            "net_savings": 0.0,
        }
    order = np.argpartition(-scores, k - 1)[:k]
    picked_y = y[order]
    tp = int(picked_y.sum())
    fp = int(k - tp)
    fn = int(y.sum()) - tp
    captured = float(amounts[order][picked_y == 1].sum())
    total_fraud_amount = float(amounts[y == 1].sum())
    precision = tp / max(k, 1)
    recall = tp / max(int(y.sum()), 1)
    return {
        "alerts": int(k),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "captured_amount_rate": float(captured / max(total_fraud_amount, 1e-12)),
        "net_savings": float(captured - fp * float(review_cost)),
        "tp": tp,
        "fp": fp,
    }


def search_candidates(
    validation: pd.DataFrame,
    budget: float = 0.03,
    convention: str = "round",
    review_cost: float = 5.0,
) -> pd.DataFrame:
    """Score every candidate on validation labels only."""
    required = {"TransactionAmt", "isFraud", *COMPONENTS}
    missing = sorted(required.difference(validation.columns))
    if missing:
        raise KeyError(f"validation frame missing columns: {missing}")

    y = validation["isFraud"].to_numpy(dtype=np.int8)
    amounts = validation["TransactionAmt"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for name, weights in candidate_weights():
        score = blend_score(validation, weights)
        metrics = _fast_budget_metrics(
            y, amounts, score, budget, convention, review_cost
        )
        rows.append(
            {
                "selector": name,
                "weights": json.dumps(weights, sort_keys=True),
                **{f"val_{k}": v for k, v in metrics.items()},
            }
        )
    table = pd.DataFrame(rows)
    if len(table) != EXPECTED_CANDIDATES:
        raise AssertionError(
            f"candidate table has {len(table)} rows, expected {EXPECTED_CANDIDATES}"
        )
    return table


def select_winner(
    table: pd.DataFrame, metric: str = "val_net_savings"
) -> dict[str, Any]:
    if metric not in table.columns:
        raise KeyError(metric)
    row = table.loc[table[metric].idxmax()].to_dict()
    row["weights"] = json.loads(row["weights"]) if isinstance(row["weights"], str) else row["weights"]
    return row


def amount_alpha_curve(
    validation: pd.DataFrame,
    weights: dict[str, float],
    alphas: list[float],
    budget: float = 0.05,
    convention: str = "round",
    review_cost: float = 5.0,
) -> tuple[float, pd.DataFrame]:
    """Select score x amount^alpha on validation net savings, per recovered protocol."""
    y = validation["isFraud"].to_numpy(dtype=np.int8)
    amounts = validation["TransactionAmt"].to_numpy(dtype=float)
    base_score = blend_score(validation, weights)
    rows = []
    for alpha in alphas:
        score = base_score * np.power(np.maximum(amounts, 0.0), float(alpha))
        metrics = _fast_budget_metrics(
            y, amounts, score, budget, convention, review_cost
        )
        rows.append({"amount_alpha": float(alpha), **metrics})
    table = pd.DataFrame(rows)
    best = table.loc[table["net_savings"].idxmax()].to_dict()
    return float(best["amount_alpha"]), table


def policy_scores(
    frame: pd.DataFrame, weights: dict[str, float]
) -> np.ndarray:
    return blend_score(frame, weights)


def equal_weight_scores(frame: pd.DataFrame) -> np.ndarray:
    """Equal-weight 0.25 blend across the four active components."""
    weights = {
        "base": 0.25,
        "graph_row": 0.25,
        "graph_temporal": 0.25,
        "domain075": 0.25,
    }
    return blend_score(frame, weights)


def grid_stability_audit(
    val_table: pd.DataFrame,
    holdout_frame: pd.DataFrame,
    holdout_y: np.ndarray,
    holdout_amounts: np.ndarray,
    winner_weights: dict[str, float],
    budget: float = 0.03,
    convention: str = "round",
    review_cost: float = 5.0,
) -> dict[str, Any]:
    """Reviewer 1.7b: validation-vs-holdout rank correlation & +/-0.025 neighbor perturbations."""
    from scipy.stats import kendalltau, spearmanr

    val_net = val_table["val_net_savings"].to_numpy(dtype=float)
    val_f1 = val_table["val_f1"].to_numpy(dtype=float)

    holdout_nets = []
    holdout_f1s = []
    neighbors = []
    for _, row in val_table.iterrows():
        w = json.loads(row["weights"]) if isinstance(row["weights"], str) else row["weights"]
        s = blend_score(holdout_frame, w)
        m = _fast_budget_metrics(holdout_y, holdout_amounts, s, budget, convention, review_cost)
        holdout_nets.append(m["net_savings"])
        holdout_f1s.append(m["f1"])
        l1 = sum(abs(float(w.get(k, 0.0)) - float(winner_weights.get(k, 0.0))) for k in COMPONENTS)
        if abs(l1 - 0.05) < 1e-9:
            neighbors.append({
                "selector": row["selector"],
                "weights": w,
                "val_f1": float(row["val_f1"]),
                "val_net_savings": float(row["val_net_savings"]),
                "holdout_f1": float(m["f1"]),
                "holdout_net_savings": float(m["net_savings"]),
                "holdout_tp": int(m["tp"]),
            })

    sp_net = spearmanr(val_net, holdout_nets)
    kt_net = kendalltau(val_net, holdout_nets)
    sp_f1 = spearmanr(val_f1, holdout_f1s)
    kt_f1 = kendalltau(val_f1, holdout_f1s)
    return {
        "spearman_net_savings": float(sp_net.statistic),
        "kendall_net_savings": float(kt_net.statistic),
        "spearman_f1": float(sp_f1.statistic),
        "kendall_f1": float(kt_f1.statistic),
        "neighbor_count": len(neighbors),
        "neighbors": neighbors,
    }
