"""Fixed-budget metrics, frozen thresholds, daily quotas, and value policies."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

DAY_SECONDS = 86_400


def budget_count(n: int, budget: float, convention: str = "round") -> int:
    if n <= 0:
        return 0
    if convention == "round":
        k = int(round(n * budget))
    elif convention == "ceil":
        k = int(math.ceil(n * budget))
    elif convention == "floor":
        k = int(math.floor(n * budget))
    else:
        raise ValueError(f"unknown budget convention: {convention}")
    return max(1, min(n, k))


def _tie_keys(
    scores: np.ndarray,
    dt: np.ndarray | None,
    txn: np.ndarray | None,
) -> tuple[np.ndarray, ...]:
    n = len(scores)
    if dt is None:
        dt = np.zeros(n, dtype=np.int64)
    if txn is None:
        txn = np.arange(n, dtype=np.int64)
    return (np.asarray(txn), np.asarray(dt), -np.asarray(scores, dtype=float))


def top_k_indices(
    scores: np.ndarray,
    k: int,
    dt: np.ndarray | None = None,
    txn: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic top-k: score desc, then time, then TransactionID."""
    scores = np.asarray(scores, dtype=float)
    k = max(0, min(int(k), len(scores)))
    if k == 0:
        return np.empty(0, dtype=np.int64)
    order = np.lexsort(_tie_keys(scores, dt, txn))
    return order[:k].astype(np.int64)


def _ranking_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
    }


def metrics_from_indices(
    y: np.ndarray,
    amounts: np.ndarray,
    selected: np.ndarray,
    scores: np.ndarray | None = None,
    review_cost: float = 5.0,
    budget: float | None = None,
    convention: str | None = None,
) -> dict[str, Any]:
    """Metrics for an explicit selected set; ranking metrics use all scores."""
    y = np.asarray(y, dtype=np.int8)
    amounts = np.asarray(amounts, dtype=float)
    selected = np.asarray(selected, dtype=np.int64)
    picked_y = y[selected]
    tp = int(picked_y.sum())
    fp = int(len(selected) - tp)
    fn = int(y.sum()) - tp
    tn = int(len(y) - y.sum() - fp)
    captured = float(amounts[selected][picked_y == 1].sum())
    total_fraud_amount = float(amounts[y == 1].sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    out: dict[str, Any] = {
        "alerts": int(len(selected)),
        "alert_rate": float(len(selected) / len(y)) if len(y) else 0.0,
        "budget": budget,
        "convention": convention,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "fpr": float(fp / max(fp + tn, 1)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "captured_fraud_amount": captured,
        "captured_amount_rate": float(
            captured / max(total_fraud_amount, 1e-12)
        ),
        "net_savings": float(captured - fp * float(review_cost)),
        "review_cost": float(review_cost),
        "total_fraud_amount": total_fraud_amount,
    }
    if scores is not None:
        out.update(_ranking_metrics(y, scores))
    return out


def budget_metrics(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    budget: float,
    convention: str = "round",
    review_cost: float = 5.0,
    dt: np.ndarray | None = None,
    txn: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fixed-budget top-k metrics, no threshold calibration on evaluation labels."""
    scores = np.asarray(scores, dtype=float)
    k = budget_count(len(scores), budget, convention)
    selected = top_k_indices(scores, k, dt=dt, txn=txn)
    return metrics_from_indices(
        y,
        amounts,
        selected,
        scores=scores,
        review_cost=review_cost,
        budget=budget,
        convention=convention,
    )


def freeze_threshold(
    validation_scores: np.ndarray,
    budget: float,
    convention: str = "round",
) -> float:
    """Freeze a validation-only score threshold at the selected budget."""
    scores = np.asarray(validation_scores, dtype=float)
    k = budget_count(len(scores), budget, convention)
    if k == 0:
        return float("inf")
    return float(np.partition(scores, len(scores) - k)[len(scores) - k])


def threshold_metrics(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_cost: float = 5.0,
) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=float)
    selected = np.flatnonzero(scores >= float(threshold)).astype(np.int64)
    out = metrics_from_indices(
        y,
        amounts,
        selected,
        scores=scores,
        review_cost=review_cost,
        budget=None,
        convention="frozen_threshold",
    )
    out["threshold"] = float(threshold)
    return out


def daily_quota_indices(
    dt: np.ndarray,
    scores: np.ndarray,
    budget: float,
    convention: str = "ceil",
    day_seconds: int = DAY_SECONDS,
) -> np.ndarray:
    """One quota per calendar day, rounded independently like the benchmark."""
    dt = np.asarray(dt, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    days = dt // int(day_seconds)
    selected: list[np.ndarray] = []
    for day in np.unique(days):
        idx = np.flatnonzero(days == day)
        k = budget_count(len(idx), budget, convention)
        selected.append(idx[top_k_indices(scores[idx], k, dt=dt[idx], txn=idx)])
    if not selected:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(selected)).astype(np.int64)


def rolling_mature_budget_indices(
    dt: np.ndarray,
    scores: np.ndarray,
    budget: float,
    label_delay_days: int,
    convention: str = "ceil",
    day_seconds: int = DAY_SECONDS,
    min_mature_rows: int = 2000,
) -> np.ndarray:
    """Daily quota with a threshold calibrated on matured rows only.

    This mirrors the recovered frozen-model delayed-label benchmark: no labels
    are needed for the budget threshold itself, only scores of rows old enough
    that their labels would have matured.
    """
    dt = np.asarray(dt, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    days = dt // int(day_seconds)
    delay_seconds = int(label_delay_days) * int(day_seconds)
    selected: list[np.ndarray] = []
    for day in np.unique(days):
        day_start = int(day) * int(day_seconds)
        day_idx = np.flatnonzero(days == day)
        daily_k = budget_count(len(day_idx), budget, convention)
        mature_idx = np.flatnonzero(dt + delay_seconds <= day_start)
        if len(mature_idx) < int(min_mature_rows):
            chosen = day_idx[top_k_indices(scores[day_idx], daily_k, dt=dt[day_idx], txn=day_idx)]
        else:
            mature_k = budget_count(len(mature_idx), budget, "round")
            threshold = float(
                np.partition(scores[mature_idx], len(mature_idx) - mature_k)[
                    len(mature_idx) - mature_k
                ]
            )
            candidates = day_idx[scores[day_idx] >= threshold]
            if len(candidates) > daily_k:
                chosen = candidates[top_k_indices(scores[candidates], daily_k, dt=dt[candidates], txn=candidates)]
            else:
                chosen = candidates
        selected.append(chosen)
    if not selected:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(selected)).astype(np.int64)


def fit_isotonic(
    validation_y: np.ndarray, validation_scores: np.ndarray
) -> IsotonicRegression:
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(
        np.asarray(validation_scores, dtype=float),
        np.asarray(validation_y, dtype=int),
    )
    return calibrator


def expected_benefit_indices(
    scores: np.ndarray,
    amounts: np.ndarray,
    calibrator: IsotonicRegression,
    review_cost: float,
    budget: float,
    convention: str = "round",
    dt: np.ndarray | None = None,
    txn: np.ndarray | None = None,
    require_positive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank by calibrated probability x amount minus review cost."""
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    probability = np.clip(calibrator.predict(scores), 0.0, 1.0)
    benefit = probability * amounts - float(review_cost)
    eligible = np.flatnonzero(benefit > 0) if require_positive else np.arange(len(benefit))
    k = budget_count(len(scores), budget, convention)
    if len(eligible) == 0:
        return np.empty(0, dtype=np.int64), benefit
    if k >= len(eligible):
        chosen = eligible
    else:
        base_dt = np.asarray(
            dt if dt is not None else np.zeros(len(scores)), dtype=np.int64
        )
        base_txn = np.asarray(
            txn if txn is not None else np.arange(len(scores)), dtype=np.int64
        )
        order = np.lexsort(
            (
                base_txn[eligible],
                base_dt[eligible],
                -benefit[eligible],
            )
        )
        chosen = eligible[order[:k]]
    return np.sort(chosen).astype(np.int64), benefit


def net_savings_sensitivity(
    y: np.ndarray,
    amounts: np.ndarray,
    selected: np.ndarray,
    costs: Iterable[float],
) -> dict[str, dict[str, float]]:
    y = np.asarray(y, dtype=np.int8)
    amounts = np.asarray(amounts, dtype=float)
    selected = np.asarray(selected, dtype=np.int64)
    picked_y = y[selected]
    tp = int(picked_y.sum())
    fp = int(len(selected) - tp)
    captured = float(amounts[selected][picked_y == 1].sum())
    out: dict[str, dict[str, float]] = {}
    for cost in costs:
        out[f"{float(cost):g}"] = {
            "review_cost": float(cost),
            "tp": tp,
            "fp": fp,
            "captured_fraud_amount": captured,
            "net_savings": float(captured - fp * float(cost)),
        }
    return out


def all_alert_cost_sensitivity(
    y: np.ndarray,
    amounts: np.ndarray,
    selected: np.ndarray,
    costs: Iterable[float] = (5.0, 15.0, 25.0, 50.0),
    recovery_rates: Iterable[float] = (0.50, 0.75, 1.00),
) -> list[dict[str, float]]:
    """Reviewer 1.4 cost model: charge review cost on all alerts (TP + FP) with recovery factor gamma."""
    y = np.asarray(y, dtype=np.int8)
    amounts = np.asarray(amounts, dtype=float)
    selected = np.asarray(selected, dtype=np.int64)
    picked_y = y[selected]
    tp = int(picked_y.sum())
    fp = int(len(selected) - tp)
    alerts = int(len(selected))
    captured = float(amounts[selected][picked_y == 1].sum())
    rows: list[dict[str, float]] = []
    for gamma in recovery_rates:
        for cost in costs:
            net_all = float(gamma) * captured - float(cost) * alerts
            rows.append(
                {
                    "gamma": float(gamma),
                    "review_cost": float(cost),
                    "alerts": alerts,
                    "tp": tp,
                    "fp": fp,
                    "captured_fraud_amount": captured,
                    "net_savings_all_alerts": float(net_all),
                    "net_savings_fp_only": float(captured - fp * float(cost)),
                }
            )
    return rows


def dense_budget_curve(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    budgets: Iterable[float] | None = None,
    convention: str = "round",
    review_cost: float = 5.0,
    dt: np.ndarray | None = None,
    txn: np.ndarray | None = None,
    policy_name: str = "score",
) -> list[dict[str, Any]]:
    """Evaluate 0.5% to 25.0% in 0.5% steps (Reviewer 1.8e)."""
    if budgets is None:
        budgets = [round(0.005 * i, 4) for i in range(1, 51)]
    rows: list[dict[str, Any]] = []
    for b in budgets:
        m = budget_metrics(
            y,
            scores,
            amounts,
            budget=float(b),
            convention=convention,
            review_cost=review_cost,
            dt=dt,
            txn=txn,
        )
        m["policy"] = policy_name
        rows.append(m)
    return rows


def selection_to_mask(selected: np.ndarray, n: int) -> np.ndarray:
    mask = np.zeros(int(n), dtype=bool)
    mask[np.asarray(selected, dtype=np.int64)] = True
    return mask
