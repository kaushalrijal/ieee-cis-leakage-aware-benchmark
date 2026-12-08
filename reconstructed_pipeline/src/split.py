"""Chronological 70/15/15 split with a physically masked holdout.

Recovered behaviour (see RECOVERY_REPORT.md section 4):

    df.sort_values("TransactionDT", kind="mergesort")
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

The full IEEE-CIS training table has 590,540 rows, so the splits are
413,378 / 88,581 / 88,581.  The holdout has 3,083 frauds and 469,608.521 in
fraud amount.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CORE_COLUMNS = ("TransactionID", "TransactionDT", "TransactionAmt", "isFraud")


@dataclass
class SplitBundle:
    """Model-facing frames plus holdout truth kept outside the feature path."""

    train: pd.DataFrame
    validation: pd.DataFrame
    holdout: pd.DataFrame
    holdout_truth: pd.DataFrame
    audit: dict[str, Any]


def downcast(frame: pd.DataFrame) -> pd.DataFrame:
    """Downcast like the recovered scripts, while preserving exact audit columns."""
    for col in frame.select_dtypes(include=["float64"]).columns:
        if col not in CORE_COLUMNS:
            frame[col] = frame[col].astype("float32")
    for col in frame.select_dtypes(include=["int64"]).columns:
        if col not in ("TransactionID", "TransactionDT", "isFraud"):
            frame[col] = pd.to_numeric(frame[col], downcast="integer")
    return frame


def load_ieee(
    data_dir: str | Path,
    transaction_file: str = "train_transaction.csv",
    identity_file: str = "train_identity.csv",
    max_rows: int = 0,
) -> pd.DataFrame:
    """Load and merge the IEEE-CIS training CSVs exactly as recovered."""
    data_dir = Path(data_dir)
    tx_path = data_dir / transaction_file
    id_path = data_dir / identity_file
    if not tx_path.exists() or not id_path.exists():
        raise FileNotFoundError(
            f"missing IEEE-CIS files in {data_dir}: {transaction_file}, {identity_file}"
        )

    print(f"loading {tx_path}", flush=True)
    tx = pd.read_csv(tx_path)
    print(f"loading {id_path}", flush=True)
    ident = pd.read_csv(id_path)
    df = tx.merge(ident, on="TransactionID", how="left")
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    if max_rows and max_rows < len(df):
        df = df.iloc[:max_rows].copy()
    return downcast(df)


def chronological_split(
    df: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exact recovered row-count split.  No shuffling for the primary protocol."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be < 1")

    n = len(df)
    train_end = int(n * train_fraction)
    val_end = int(n * (train_fraction + validation_fraction))
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
    )


def random_split_diagnostic(
    df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recovered random-split diagnostic, kept explicitly non-deployable."""
    train_val, test = train_test_split(
        df, test_size=0.15, stratify=df["isFraud"], random_state=seed
    )
    train, val = train_test_split(
        train_val,
        test_size=0.15 / 0.85,
        stratify=train_val["isFraud"],
        random_state=seed,
    )
    return (
        train.sort_values("TransactionDT").copy(),
        val.sort_values("TransactionDT").copy(),
        test.sort_values("TransactionDT").copy(),
    )


def audit_frame(frame: pd.DataFrame, name: str) -> dict[str, Any]:
    """Small, JSON-safe audit record."""
    n = int(len(frame))
    frauds = int(frame["isFraud"].sum()) if "isFraud" in frame else None
    return {
        "name": name,
        "rows": n,
        "frauds": frauds,
        "fraud_rate": float(frauds / n) if frauds is not None and n else None,
        "amount_total": float(frame["TransactionAmt"].sum()),
        "amount_fraud": (
            float(frame.loc[frame["isFraud"] == 1, "TransactionAmt"].sum())
            if "isFraud" in frame
            else None
        ),
        "dt_min": int(frame["TransactionDT"].min()),
        "dt_max": int(frame["TransactionDT"].max()),
        "transaction_id_min": int(frame["TransactionID"].min()),
        "transaction_id_max": int(frame["TransactionID"].max()),
    }


def mask_holdout_labels(holdout: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove ``isFraud`` from the model-facing holdout and keep truth separately."""
    truth_columns = [c for c in CORE_COLUMNS if c in holdout.columns]
    truth = holdout[truth_columns].copy()
    masked = holdout.drop(columns=["isFraud"]).copy()
    if "isFraud" in masked.columns:
        raise AssertionError("holdout label masking failed")
    return masked, truth


def expected_split_audit(
    train: pd.DataFrame, validation: pd.DataFrame, holdout: pd.DataFrame
) -> dict[str, Any]:
    return {
        "train": audit_frame(train, "train"),
        "validation": audit_frame(validation, "validation"),
        "holdout": audit_frame(holdout, "holdout"),
        "random_split_seed": None,
    }


def assert_expected_full_split(
    audit: dict[str, Any],
    expected_rows: int = 590540,
    expected_split_rows: tuple[int, int, int] = (413378, 88581, 88581),
    expected_holdout_fraud: int = 3083,
    expected_holdout_fraud_amount: float = 469608.521,
    amount_tolerance: float = 0.01,
) -> None:
    """Fail loudly if the recovered full-data contract is broken."""
    actual_rows = sum(audit[name]["rows"] for name in ("train", "validation", "holdout"))
    actual_splits = tuple(
        audit[name]["rows"] for name in ("train", "validation", "holdout")
    )
    if actual_rows != expected_rows:
        raise AssertionError(f"row count {actual_rows} != expected {expected_rows}")
    if actual_splits != tuple(expected_split_rows):
        raise AssertionError(f"split sizes {actual_splits} != expected {expected_split_rows}")

    holdout = audit["holdout"]
    if holdout["frauds"] != expected_holdout_fraud:
        raise AssertionError(
            f"holdout frauds {holdout['frauds']} != expected {expected_holdout_fraud}"
        )
    delta = abs(float(holdout["amount_fraud"]) - float(expected_holdout_fraud_amount))
    if delta > amount_tolerance:
        raise AssertionError(
            "holdout fraud amount "
            f"{holdout['amount_fraud']:.6f} != expected "
            f"{expected_holdout_fraud_amount:.6f} (delta {delta:.6f})"
        )


def prepare_data(
    data_cfg: dict[str, Any], max_rows: int | None = None, data_dir: str | Path | None = None
) -> SplitBundle:
    """Load, split, audit, and mask.  Called by the end-to-end runner."""
    directory = Path(data_dir if data_dir is not None else data_cfg["data_dir"])
    rows = int(max_rows if max_rows is not None else data_cfg.get("max_rows", 0) or 0)
    df = load_ieee(
        directory,
        transaction_file=data_cfg.get("transaction_file", "train_transaction.csv"),
        identity_file=data_cfg.get("identity_file", "train_identity.csv"),
        max_rows=rows,
    )
    train, validation, holdout = chronological_split(
        df,
        train_fraction=float(data_cfg.get("train_fraction", 0.70)),
        validation_fraction=float(data_cfg.get("validation_fraction", 0.15)),
    )
    audit = expected_split_audit(train, validation, holdout)
    audit["source_rows"] = int(len(df))
    audit["max_rows"] = rows
    audit["random_split_seed"] = None
    if data_cfg.get("random_diagnostic", True):
        audit["random_diagnostic"] = random_diagnostic_summary(
            df, seed=int(data_cfg.get("random_diagnostic_seed", 42))
        )

    is_full = (
        rows == 0
        and int(data_cfg.get("expected_rows", 0)) == 590540
        and data_cfg.get("assert_full_dataset", True)
    )
    if is_full:
        assert_expected_full_split(
            audit,
            expected_rows=int(data_cfg.get("expected_rows", 590540)),
            expected_split_rows=tuple(
                int(v) for v in data_cfg.get("expected_split_rows", (413378, 88581, 88581))
            ),
            expected_holdout_fraud=int(data_cfg.get("expected_holdout_fraud", 3083)),
            expected_holdout_fraud_amount=float(
                data_cfg.get("expected_holdout_fraud_amount", 469608.521)
            ),
        )

    holdout_masked, holdout_truth = mask_holdout_labels(holdout)
    return SplitBundle(
        train=train,
        validation=validation,
        holdout=holdout_masked,
        holdout_truth=holdout_truth,
        audit=audit,
    )


def random_diagnostic_summary(df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """Run the recovered stratified random split and return audit numbers."""
    train, val, test = random_split_diagnostic(df, seed=seed)
    summary = {
        "seed": seed,
        "train": audit_frame(train, "train"),
        "validation": audit_frame(val, "validation"),
        "holdout": audit_frame(test, "random_test"),
    }
    summary["label"] = "inflated / not deployable (temporal leakage diagnostic)"
    return summary
