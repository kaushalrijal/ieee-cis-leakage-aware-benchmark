"""Entity-clustered and day-blocked bootstrap with the queue recomputed inside."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import trim_mean
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluate import budget_count


def _metric_values(
    y: np.ndarray,
    amounts: np.ndarray,
    scores: np.ndarray,
    k: int,
    review_cost: float,
) -> dict[str, float]:
    order = np.argpartition(-scores, k - 1)[:k]
    picked_y = y[order]
    tp = int(picked_y.sum())
    fp = int(k - tp)
    fn = int(y.sum()) - tp
    captured_amts = amounts[order][picked_y == 1]
    captured = float(captured_amts.sum())
    total_fraud_amount = float(amounts[y == 1].sum())
    precision = tp / max(k, 1)
    recall = tp / max(int(y.sum()), 1)
    roc = float(roc_auc_score(y, scores)) if len(np.unique(y)) >= 2 else float("nan")
    pr = float(average_precision_score(y, scores)) if len(np.unique(y)) >= 2 else float("nan")
    med_amt = float(np.median(captured_amts)) if len(captured_amts) > 0 else 0.0
    trim_amt = float(trim_mean(captured_amts, 0.05)) if len(captured_amts) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "roc_auc": roc,
        "pr_auc": pr,
        "captured_amount_rate": float(captured / max(total_fraud_amount, 1e-12)),
        "median_captured_fraud_amt": med_amt,
        "trimmed_5pct_captured_fraud_amt": trim_amt,
        "net_savings": float(captured - fp * float(review_cost)),
    }


def _group_indices(codes: np.ndarray, n_groups: int) -> list[np.ndarray]:
    return [np.flatnonzero(codes == group) for group in range(n_groups)]


def _bootstrap_scheme(
    y: np.ndarray,
    amounts: np.ndarray,
    dt: np.ndarray,
    scores_by_policy: dict[str, np.ndarray],
    groups: list[np.ndarray],
    budget: float,
    convention: str,
    review_cost: float,
    B: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    metrics: dict[str, list[float]] = {}
    for name in scores_by_policy:
        metrics[name] = []
    delta_keys = (
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "captured_amount_rate",
        "net_savings",
    )
    for metric in delta_keys:
        metrics[f"delta_{metric}"] = []

    n_groups = len(groups)
    for _ in range(int(B)):
        sampled_groups = rng.integers(0, n_groups, n_groups)
        idx = np.concatenate([groups[group] for group in sampled_groups])
        k = budget_count(len(idx), budget, convention)
        y_s = y[idx]
        amount_s = amounts[idx]
        per_policy = {
            name: _metric_values(y_s, amount_s, scores[idx], k, review_cost)
            for name, scores in scores_by_policy.items()
        }
        for name, values in per_policy.items():
            for metric, value in values.items():
                metrics[name].append(float(value))
        if "selected" in per_policy and "baseline" in per_policy:
            for metric in delta_keys:
                metrics[f"delta_{metric}"].append(
                    per_policy["selected"][metric] - per_policy["baseline"][metric]
                )
    return metrics


def _summarize(
    metrics: dict[str, list[float]], scheme: str, B: int, seed: int
) -> pd.DataFrame:
    rows = []
    for name, values in metrics.items():
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        rows.append(
            {
                "scheme": scheme,
                "metric": name,
                "B": int(B),
                "seed": int(seed),
                "mean": float(np.mean(arr)),
                "p2_5": float(np.quantile(arr, 0.025)),
                "median": float(np.quantile(arr, 0.5)),
                "p97_5": float(np.quantile(arr, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_intervals(
    truth: pd.DataFrame,
    scores_by_policy: dict[str, np.ndarray],
    budget: float = 0.03,
    B: int = 5000,
    seed: int = 20260702,
    cluster_column: str = "full_card",
    day_seconds: int = 86_400,
    convention: str = "round",
    review_cost: float = 5.0,
) -> dict[str, pd.DataFrame]:
    """Recompute the top-budget queue inside every cluster/day resample.

    ``scores_by_policy`` must contain ``selected`` and, for paired deltas,
    ``baseline``.  Resampling is with replacement and keeps all rows of a
    cluster/day together.
    """
    required = {"isFraud", "TransactionAmt", "TransactionDT"}
    missing = required.difference(truth.columns)
    if missing:
        raise KeyError(f"truth frame missing columns: {sorted(missing)}")
    n = len(truth)
    for name, scores in scores_by_policy.items():
        if len(scores) != n:
            raise ValueError(f"score length mismatch for {name}: {len(scores)} != {n}")

    y = truth["isFraud"].to_numpy(dtype=np.int8)
    amounts = truth["TransactionAmt"].to_numpy(dtype=float)
    dt = truth["TransactionDT"].to_numpy(dtype=np.int64)

    if cluster_column not in truth.columns:
        cluster_values = truth["TransactionID"].astype("string")
    else:
        cluster_values = truth[cluster_column].astype("string").fillna("__nan__")
    cluster_codes, cluster_uniques = pd.factorize(cluster_values, sort=True)
    cluster_groups = _group_indices(cluster_codes, len(cluster_uniques))

    day_codes, day_uniques = pd.factorize(dt // int(day_seconds), sort=True)
    day_groups = _group_indices(day_codes, len(day_uniques))

    results: dict[str, pd.DataFrame] = {}
    for scheme, groups, offset in (
        ("entity_cluster", cluster_groups, 0),
        ("day_block", day_groups, 1),
    ):
        rng = np.random.default_rng(int(seed) + offset)
        metrics = _bootstrap_scheme(
            y,
            amounts,
            dt,
            scores_by_policy,
            groups,
            budget=budget,
            convention=convention,
            review_cost=review_cost,
            B=B,
            rng=rng,
        )
        results[scheme] = _summarize(metrics, scheme, B, int(seed) + offset)
    return results


def bootstrap_summary_json(results: dict[str, pd.DataFrame]) -> dict[str, Any]:
    return {
        scheme: frame.to_dict(orient="records")
        for scheme, frame in results.items()
    }
