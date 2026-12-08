"""Four recovered feature views with label-maturity gating.

Recovered views
---------------
base
    The tabular view from ``run_full_ieee_experiment.py``: derived time and
    amount fields, base composites, train-only frequencies and amount
    statistics, and smoothed target encodings.
row
    The strict row-only graph view: raw columns plus derived fields, excluding
    graph composites, train-only aggregates, temporal markers, and supervised
    entity risk.
static_graph
    Row columns plus graph composites, train-only graph aggregates, and
    supervised entity risk; no temporal markers.
temporal_graph
    Everything, including prior-count, recency, prior-amount, unique-pair, and
    rolling-window history.

Label maturity
--------------
A label is usable for a decision at time ``t`` only when
``TransactionDT + label_delay_days * 86400 <= t``.  Training rows whose labels
are not mature at the evaluation-window start are dropped.  Supervised entity
priors for evaluation rows use only train labels matured by that start.
Holdout labels never enter these builders; the holdout frame passed here has no
``isFraud`` column at all.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype
from pandas.errors import PerformanceWarning

from .entities import (
    BASE_AMOUNT_COLS,
    BASE_COMBOS,
    BASE_COUNT_COLS,
    BASE_TARGET_COLS,
    ENTITY_COLS,
    ROLLING_ENTITY_COLS,
    ROLLING_WINDOWS,
    UNIQUE_PAIRS,
    add_base_keys,
    add_graph_keys,
)

DAY_SECONDS = 86_400
DROP_COLUMNS = {"isFraud", "TransactionID", "_source", "_row_order"}
warnings.filterwarnings("ignore", category=PerformanceWarning)
TEMPORAL_MARKERS = ("_seen_count_prior", "_time_since_prev", "_unique_", "_prior_mean")
SUPERVISED_MARKERS = ("_fraud_rate_prior", "_fraud_count_prior")


@dataclass
class ViewMatrices:
    view: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_eval: pd.DataFrame
    y_eval: np.ndarray | None
    feature_names: list[str]
    categorical: list[str]
    train_rows: int
    eval_rows: int
    dropped_train_rows: int
    label_delay_days: int
    eval_cutoff: int

    def summary(self) -> dict[str, Any]:
        return {
            "view": self.view,
            "train_rows": int(self.train_rows),
            "eval_rows": int(self.eval_rows),
            "dropped_train_rows": int(self.dropped_train_rows),
            "features": int(len(self.feature_names)),
            "categorical_features": int(len(self.categorical)),
            "label_delay_days": int(self.label_delay_days),
            "eval_cutoff": int(self.eval_cutoff),
        }


def _feature_cfg(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("features", {})


def mature_mask(
    frame: pd.DataFrame, label_delay_days: int, as_of: int
) -> np.ndarray:
    """Rows whose labels have matured by ``as_of``."""
    if label_delay_days not in (0, 7, 14, 30):
        raise ValueError("label_delay_days must be one of 0, 7, 14, 30")
    dt = frame["TransactionDT"].to_numpy(dtype=np.int64)
    return dt + label_delay_days * DAY_SECONDS <= int(as_of)


def build_view_matrices(
    train: pd.DataFrame,
    eval_frame: pd.DataFrame,
    view: str,
    config: dict[str, Any],
    label_delay_days: int,
) -> ViewMatrices:
    """Build one view.  ``eval_frame`` may be label-free (holdout)."""
    if "isFraud" not in train.columns:
        raise ValueError("training frame must include isFraud")
    if view == "base":
        return _build_base_view(train, eval_frame, config, label_delay_days)
    if view in {"row", "static_graph", "temporal_graph"}:
        return _build_graph_view(train, eval_frame, view, config, label_delay_days)
    raise ValueError(f"unknown view: {view}")


def _build_base_view(
    train: pd.DataFrame,
    eval_frame: pd.DataFrame,
    config: dict[str, Any],
    label_delay_days: int,
) -> ViewMatrices:
    cfg = _feature_cfg(config)
    missing = str(cfg.get("missing_token", "__nan__"))
    delimiter = str(cfg.get("base_delimiter", "_"))
    smooth = float(cfg.get("target_encoding_smoothing", 40.0))

    train_all = train.copy()
    eval_copy = eval_frame.copy()
    train_all, eval_copy = _add_base_label_free(
        [train_all, eval_copy], train_all, delimiter=delimiter, missing=missing
    )

    eval_cutoff = int(eval_copy["TransactionDT"].min())
    _add_base_train_target_encodings(
        train_all,
        label_delay_days=label_delay_days,
        smooth=smooth,
        missing=missing,
        eval_cutoff=eval_cutoff,
    )
    _add_base_eval_target_encodings(
        train_all,
        eval_copy,
        label_delay_days=label_delay_days,
        smooth=smooth,
        missing=missing,
        eval_cutoff=eval_cutoff,
    )

    features = [c for c in train_all.columns if c not in DROP_COLUMNS]
    mask = mature_mask(train_all, label_delay_days, eval_cutoff)
    return _finalize(
        "base",
        train_all,
        eval_copy,
        features,
        mask,
        label_delay_days,
        eval_cutoff,
        config,
    )


def _build_graph_view(
    train: pd.DataFrame,
    eval_frame: pd.DataFrame,
    view: str,
    config: dict[str, Any],
    label_delay_days: int,
) -> ViewMatrices:
    cfg = _feature_cfg(config)
    missing = str(cfg.get("missing_token", "__nan__"))
    delimiter = str(cfg.get("graph_delimiter", "|"))
    smooth = float(cfg.get("graph_risk_smoothing", 50.0))
    # The recovered scripts computed temporal history before selecting feature
    # sets, so even the "row" artifact retains *_amt_mean_prior and rolling
    # counts while excluding the marker columns below.
    static = view in {"static_graph", "temporal_graph"}

    train_all = train.copy()
    eval_copy = eval_frame.copy()
    eval_has_labels = "isFraud" in eval_copy.columns
    train_all["_source"] = np.int8(0)
    eval_copy["_source"] = np.int8(1)
    train_all["_row_order"] = np.arange(len(train_all), dtype=np.int64)
    eval_copy["_row_order"] = np.arange(len(eval_copy), dtype=np.int64)
    combined = pd.concat([train_all, eval_copy], ignore_index=True, sort=False)
    combined = combined.sort_values(
        ["TransactionDT", "TransactionID", "_source"], kind="mergesort"
    ).reset_index(drop=True)

    combined = add_graph_keys(combined, delimiter=delimiter, missing=missing)
    combined = _add_temporal_graph_features(
        combined, list(ENTITY_COLS), list(UNIQUE_PAIRS)
    )
    combined = _add_rolling_counts(
        combined, list(ROLLING_ENTITY_COLS), list(ROLLING_WINDOWS)
    )

    train_part = (
        combined[combined["_source"] == 0]
        .sort_values("_row_order", kind="mergesort")
        .reset_index(drop=True)
    )
    eval_part = (
        combined[combined["_source"] == 1]
        .sort_values("_row_order", kind="mergesort")
        .reset_index(drop=True)
    )
    if not eval_has_labels:
        eval_part = eval_part.drop(columns=["isFraud"], errors="ignore")
    eval_cutoff = int(eval_part["TransactionDT"].min())

    if static:
        train_part, eval_part = _add_static_train_features(
            [train_part, eval_part], train_part, missing=missing
        )
        _add_supervised_graph_risk(
            train_part,
            eval_part,
            label_delay_days=label_delay_days,
            eval_cutoff=eval_cutoff,
            smooth=smooth,
            missing=missing,
        )

    all_features = [c for c in train_part.columns if c not in DROP_COLUMNS]
    composite_cols = set(BASE_COMBOS).intersection(all_features)
    if view == "row":
        features = [
            c
            for c in all_features
            if c not in composite_cols
            and not c.endswith("_train_freq")
            and "_train_amt_" not in c
            and not c.startswith("amt_to_")
            and not any(marker in c for marker in TEMPORAL_MARKERS + SUPERVISED_MARKERS)
        ]
    elif view == "static_graph":
        features = [c for c in all_features if not any(m in c for m in TEMPORAL_MARKERS)]
    else:
        features = all_features

    mask = mature_mask(train_part, label_delay_days, eval_cutoff)
    return _finalize(
        view,
        train_part,
        eval_part,
        features,
        mask,
        label_delay_days,
        eval_cutoff,
        config,
    )


def _add_base_label_free(
    parts: list[pd.DataFrame],
    reference: pd.DataFrame,
    delimiter: str,
    missing: str,
) -> list[pd.DataFrame]:
    """Derived fields, base composites, train-only frequencies and amounts."""
    for part in parts:
        add_base_keys(part, delimiter=delimiter, missing=missing)

    count_cols = [c for c in BASE_COUNT_COLS if c in reference.columns]
    for col in count_cols:
        counts = (
            reference[col]
            .astype("string")
            .fillna(missing)
            .value_counts(dropna=False)
        )
        for part in parts:
            key = part[col].astype("string").fillna(missing)
            part[f"{col}_freq"] = key.map(counts).fillna(0).astype("float32")

    for col in [c for c in BASE_AMOUNT_COLS if c in reference.columns]:
        key_train = reference[col].astype("string").fillna(missing)
        grouped = reference.groupby(key_train, dropna=False)["TransactionAmt"]
        amt_mean = grouped.mean()
        amt_std = grouped.std().fillna(0)
        global_amt = float(reference["TransactionAmt"].mean())
        for part in parts:
            values = part[col].astype("string").fillna(missing)
            mean_col = f"{col}_amt_mean"
            part[mean_col] = values.map(amt_mean).fillna(global_amt).astype("float32")
            part[f"{col}_amt_std"] = values.map(amt_std).fillna(0).astype("float32")
            part[f"amt_to_{col}_mean"] = (
                part["TransactionAmt"] / (part[mean_col] + 1e-6)
            ).astype("float32")
    return parts


def _add_base_train_target_encodings(
    train: pd.DataFrame,
    label_delay_days: int,
    smooth: float,
    missing: str,
    eval_cutoff: int,
) -> None:
    eligible = mature_mask(train, label_delay_days, eval_cutoff)
    prior = float(train.loc[eligible, "isFraud"].mean()) if eligible.any() else float(
        train["isFraud"].mean()
    )
    for col in [c for c in BASE_TARGET_COLS if c in train.columns]:
        train[f"{col}_te"] = _maturity_cumulative_encoding(
            train,
            col,
            label_delay_days=label_delay_days,
            prior=prior,
            smooth=smooth,
            missing=missing,
        ).astype("float32")


def _add_base_eval_target_encodings(
    train: pd.DataFrame,
    eval_frame: pd.DataFrame,
    label_delay_days: int,
    smooth: float,
    missing: str,
    eval_cutoff: int,
) -> None:
    eligible = train[mature_mask(train, label_delay_days, eval_cutoff)]
    prior = float(eligible["isFraud"].mean()) if len(eligible) else float(
        train["isFraud"].mean()
    )
    for col in [c for c in BASE_TARGET_COLS if c in train.columns]:
        rate, count = _entity_stats(eligible, col, prior, smooth, missing)
        key = eval_frame[col].astype("string").fillna(missing)
        eval_frame[f"{col}_te"] = key.map(rate).fillna(prior).astype("float32")


def _entity_stats(
    train: pd.DataFrame,
    col: str,
    prior: float,
    smooth: float,
    missing: str,
) -> tuple[pd.Series, pd.Series]:
    key = train[col].astype("string").fillna(missing)
    stats = train.groupby(key, dropna=False)["isFraud"].agg(["sum", "count"])
    rate = (stats["sum"] + prior * smooth) / (stats["count"] + smooth)
    count = stats["sum"].astype("float32")
    return rate, count


def _maturity_cumulative_encoding(
    frame: pd.DataFrame,
    col: str,
    label_delay_days: int,
    prior: float,
    smooth: float,
    missing: str,
) -> np.ndarray:
    """Per-row prior fraud rate using only labels matured at that row's time."""
    key = frame[col].astype("string").fillna(missing)
    y = frame["isFraud"].to_numpy(dtype=np.float64)
    dt = frame["TransactionDT"].to_numpy(dtype=np.int64)
    out = np.empty(len(frame), dtype=np.float64)
    delay_seconds = label_delay_days * DAY_SECONDS

    for _, positions in key.groupby(key, sort=False).indices.items():
        idx = np.asarray(positions, dtype=np.int64)
        idx = idx[np.argsort(dt[idx], kind="mergesort")]
        y_group = y[idx]
        dt_group = dt[idx]
        cumulative = np.concatenate(([0.0], np.cumsum(y_group)))
        if label_delay_days == 0:
            count = np.arange(len(idx), dtype=np.int64)
            prior_sum = cumulative[:-1]
        else:
            count = np.searchsorted(
                dt_group, dt_group - delay_seconds, side="right"
            ).astype(np.int64)
            prior_sum = cumulative[count]
        out[idx] = (prior_sum + prior * smooth) / (count + smooth)
    return out


def _add_temporal_graph_features(
    df: pd.DataFrame,
    entity_cols: list[str],
    unique_pairs: list[tuple[str, str]],
) -> pd.DataFrame:
    amount = df["TransactionAmt"]
    dt = df["TransactionDT"]
    for col in entity_cols:
        if col not in df.columns:
            continue
        key = df[col].astype("string").fillna("__nan__")
        count = key.groupby(key).cumcount().astype("float32")
        prior_sum = amount.groupby(key).cumsum() - amount
        mean = prior_sum / count.replace(0, np.nan)
        prev_dt = dt.groupby(key).shift(1)

        df[f"{col}_seen_count_prior"] = count
        df[f"{col}_amt_mean_prior"] = mean.fillna(-1).astype("float32")
        df[f"amt_to_{col}_prior_mean"] = (
            amount / (df[f"{col}_amt_mean_prior"].replace(-1, np.nan) + 1e-6)
        ).fillna(-1).astype("float32")
        df[f"{col}_time_since_prev"] = (dt - prev_dt).fillna(-1).astype("float32")

    for left, right in unique_pairs:
        if left not in df.columns or right not in df.columns:
            continue
        left_values = df[left].astype("string").fillna("__nan__").to_numpy()
        right_values = df[right].astype("string").fillna("__nan__").to_numpy()
        seen: dict[str, set[str]] = defaultdict(set)
        out = np.empty(len(df), dtype=np.float32)
        for i, (lval, rval) in enumerate(zip(left_values, right_values)):
            bucket = seen[lval]
            out[i] = len(bucket)
            bucket.add(rval)
        df[f"{left}_unique_{right}_prior"] = out
    return df


def _add_rolling_counts(
    df: pd.DataFrame, entity_cols: list[str], windows: list[int]
) -> pd.DataFrame:
    dts = df["TransactionDT"].to_numpy(dtype=np.int64)
    for col in entity_cols:
        if col not in df.columns:
            continue
        keys = df[col].astype("string").fillna("__nan__").to_numpy()
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, key in enumerate(keys):
            groups[key].append(idx)
        for window in windows:
            out = np.zeros(len(df), dtype=np.float32)
            for indices in groups.values():
                left = 0
                for right, row_idx in enumerate(indices):
                    while dts[row_idx] - dts[indices[left]] > window:
                        left += 1
                    out[row_idx] = right - left
            label = window // 3600 if window >= 3600 else window
            suffix = "h" if window >= 3600 else "s"
            df[f"{col}_count_prev_{label}{suffix}"] = out
    return df


def _add_static_train_features(
    parts: list[pd.DataFrame],
    reference: pd.DataFrame,
    missing: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    count_cols = [col for col in ENTITY_COLS if col in reference.columns]
    for col in count_cols:
        counts = (
            reference[col]
            .astype("string")
            .fillna(missing)
            .value_counts(dropna=False)
        )
        for part in parts:
            key = part[col].astype("string").fillna(missing)
            part[f"{col}_train_freq"] = key.map(counts).fillna(0).astype("float32")

    amount_cols = [
        c
        for c in (
            "card1",
            "full_card",
            "product_card",
            "card1_addr1",
            "card1_card2",
            "card1_addr1_pemail",
        )
        if c in reference.columns
    ]
    for col in amount_cols:
        key_train = reference[col].astype("string").fillna(missing)
        grouped = reference.groupby(key_train, dropna=False)["TransactionAmt"]
        amount_mean = grouped.mean()
        amount_std = grouped.std().fillna(0)
        global_mean = float(reference["TransactionAmt"].mean())
        for part in parts:
            key = part[col].astype("string").fillna(missing)
            mean_col = f"{col}_train_amt_mean"
            part[mean_col] = key.map(amount_mean).fillna(global_mean).astype("float32")
            part[f"{col}_train_amt_std"] = key.map(amount_std).fillna(0).astype("float32")
            part[f"amt_to_{col}_train_mean"] = (
                part["TransactionAmt"] / (part[mean_col] + 1e-6)
            ).astype("float32")
    return parts[0], parts[1]


def _add_supervised_graph_risk(
    train: pd.DataFrame,
    eval_frame: pd.DataFrame,
    label_delay_days: int,
    eval_cutoff: int,
    smooth: float,
    missing: str,
) -> None:
    eligible = train[mature_mask(train, label_delay_days, eval_cutoff)]
    prior = float(eligible["isFraud"].mean()) if len(eligible) else float(
        train["isFraud"].mean()
    )
    for col in [c for c in ENTITY_COLS if c in train.columns]:
        train[f"{col}_fraud_rate_prior"] = _maturity_cumulative_encoding(
            train,
            col,
            label_delay_days=label_delay_days,
            prior=prior,
            smooth=smooth,
            missing=missing,
        ).astype("float32")
        train[f"{col}_fraud_count_prior"] = _maturity_cumulative_count(
            train, col, label_delay_days=label_delay_days, missing=missing
        ).astype("float32")

        rate, count = _entity_stats(eligible, col, prior, smooth, missing)
        key = eval_frame[col].astype("string").fillna(missing)
        eval_frame[f"{col}_fraud_rate_prior"] = (
            key.map(rate).fillna(prior).astype("float32")
        )
        eval_frame[f"{col}_fraud_count_prior"] = (
            key.map(count).fillna(0).astype("float32")
        )


def _maturity_cumulative_count(
    frame: pd.DataFrame,
    col: str,
    label_delay_days: int,
    missing: str,
) -> np.ndarray:
    key = frame[col].astype("string").fillna(missing)
    y = frame["isFraud"].to_numpy(dtype=np.float64)
    dt = frame["TransactionDT"].to_numpy(dtype=np.int64)
    out = np.empty(len(frame), dtype=np.float64)
    delay_seconds = label_delay_days * DAY_SECONDS
    for _, positions in key.groupby(key, sort=False).indices.items():
        idx = np.asarray(positions, dtype=np.int64)
        idx = idx[np.argsort(dt[idx], kind="mergesort")]
        dt_group = dt[idx]
        y_group = y[idx]
        cumulative = np.concatenate(([0.0], np.cumsum(y_group)))
        if label_delay_days == 0:
            count = np.arange(len(idx), dtype=np.int64)
            prior_sum = cumulative[:-1]
        else:
            count = np.searchsorted(
                dt_group, dt_group - delay_seconds, side="right"
            ).astype(np.int64)
            prior_sum = cumulative[count]
        out[idx] = prior_sum
    return out


def _is_categorical(series: pd.Series) -> bool:
    return is_object_dtype(series) or is_string_dtype(series) or isinstance(
        series.dtype, pd.CategoricalDtype
    )


def _finalize(
    view: str,
    train_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
    features: list[str],
    mask: np.ndarray,
    label_delay_days: int,
    eval_cutoff: int,
    config: dict[str, Any],
) -> ViewMatrices:
    if "isFraud" in features:
        raise AssertionError("target leaked into feature list")
    if "isFraud" in eval_frame.columns and view == "temporal_graph":
        # The holdout path never supplies isFraud; validation does.
        pass

    missing_columns = [c for c in features if c not in eval_frame.columns]
    for col in missing_columns:
        eval_frame[col] = np.nan

    categorical = [c for c in features if _is_categorical(train_frame[c])]
    for col in categorical:
        values = train_frame[col].astype("string").fillna("__nan__")
        uniques = pd.Index(np.sort(values.unique().astype(str)))
        mapping = {value: idx for idx, value in enumerate(uniques)}
        train_frame[col] = values.map(mapping).fillna(-1).astype("int32")
        eval_values = eval_frame[col].astype("string").fillna("__nan__")
        eval_frame[col] = eval_values.map(mapping).fillna(-1).astype("int32")

    X_train = train_frame.loc[mask, features].copy()
    y_train = train_frame.loc[mask, "isFraud"].to_numpy(dtype=np.int8)
    X_eval = eval_frame[features].copy()
    y_eval = (
        eval_frame["isFraud"].to_numpy(dtype=np.int8)
        if "isFraud" in eval_frame.columns
        else None
    )

    for frame in (X_train, X_eval):
        for col in features:
            if col not in categorical:
                frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(
                    "float32"
                )

    if X_train.shape[1] != len(features) or X_eval.shape[1] != len(features):
        raise AssertionError("feature matrix shape mismatch")
    if "isFraud" in X_eval.columns:
        raise AssertionError("holdout/eval target leaked into X")

    return ViewMatrices(
        view=view,
        X_train=X_train,
        y_train=y_train,
        X_eval=X_eval,
        y_eval=y_eval,
        feature_names=list(features),
        categorical=categorical,
        train_rows=int(mask.sum()),
        eval_rows=int(len(eval_frame)),
        dropped_train_rows=int((~mask).sum()),
        label_delay_days=int(label_delay_days),
        eval_cutoff=int(eval_cutoff),
    )
