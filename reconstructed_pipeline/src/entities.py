"""Exact entity definitions recovered from the graph and base experiments.

Two key builders survive and must not be conflated:

* graph views join with ``|`` and the missing token ``__nan__``;
* the base tabular view joins with ``_``.

Both produce a column named ``card1_addr1`` (among others), so the scaffold
builds the base matrix and the graph matrices separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_COMBOS: dict[str, tuple[str, ...]] = {
    "full_card": ("card1", "card2", "card3", "card4", "card5", "card6"),
    "product_card": ("ProductCD", "card1"),
    "card1_card2": ("card1", "card2"),
    "card1_addr1": ("card1", "addr1"),
    "card1_pemail": ("card1", "P_emaildomain"),
    "card1_addr1_pemail": ("card1", "addr1", "P_emaildomain"),
    "email_pair": ("P_emaildomain", "R_emaildomain"),
    "addr_pair": ("addr1", "addr2"),
    "device_browser": ("DeviceInfo", "id_31"),
    "device_id": ("id_30", "id_31", "id_33"),
    "device_full": ("DeviceType", "DeviceInfo", "id_31", "id_33"),
}

ENTITY_COLS: tuple[str, ...] = (
    "card1",
    "card2",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
    "id_31",
    "full_card",
    "product_card",
    "card1_card2",
    "card1_addr1",
    "card1_pemail",
    "card1_addr1_pemail",
    "email_pair",
    "addr_pair",
    "device_browser",
    "device_id",
    "device_full",
)

UNIQUE_PAIRS: tuple[tuple[str, str], ...] = (
    ("card1", "addr1"),
    ("card1", "P_emaildomain"),
    ("card1", "DeviceInfo"),
    ("full_card", "addr1"),
    ("full_card", "P_emaildomain"),
    ("full_card", "DeviceInfo"),
    ("addr1", "card1"),
    ("P_emaildomain", "card1"),
    ("DeviceInfo", "card1"),
    ("device_full", "full_card"),
    ("email_pair", "full_card"),
)

ROLLING_ENTITY_COLS: tuple[str, ...] = (
    "card1",
    "full_card",
    "card1_addr1_pemail",
    "DeviceInfo",
    "device_full",
)

ROLLING_WINDOWS: tuple[int, ...] = (3600, 86400, 604800)

# The base experiment's own composites and reference columns.
BASE_COMBO_DEFS: dict[str, tuple[str, ...]] = {
    "card1_card2": ("card1", "card2"),
    "card1_addr1": ("card1", "addr1"),
    "card1_card2_addr1": ("card1", "card2", "addr1"),
    "uid": ("card1", "addr1", "P_emaildomain"),
}

BASE_COUNT_COLS: tuple[str, ...] = (
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "card1_card2",
    "card1_addr1",
    "card1_card2_addr1",
    "uid",
    "DeviceInfo",
    "id_31",
)

BASE_AMOUNT_COLS: tuple[str, ...] = (
    "card1",
    "card1_addr1",
    "card1_card2_addr1",
    "uid",
)

BASE_TARGET_COLS: tuple[str, ...] = (
    "card1",
    "card2",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "card1_card2",
    "card1_addr1",
    "card1_card2_addr1",
    "uid",
    "DeviceInfo",
    "id_31",
)


def make_graph_key(
    frame: pd.DataFrame,
    cols: tuple[str, ...],
    delimiter: str = "|",
    missing: str = "__nan__",
) -> pd.Series:
    """Recovered graph key: ``col1|col2`` with ``__nan__`` for missing."""
    key = frame[cols[0]].astype("string").fillna(missing)
    for col in cols[1:]:
        key = key + delimiter + frame[col].astype("string").fillna(missing)
    return key


def make_base_key(
    frame: pd.DataFrame,
    cols: tuple[str, ...],
    delimiter: str = "_",
    missing: str = "nan",
) -> pd.Series:
    """Base-experiment key: ``col1_col2`` with the token ``nan``."""
    key = frame[cols[0]].astype("string").fillna(missing)
    for col in cols[1:]:
        key = key + delimiter + frame[col].astype("string").fillna(missing)
    return key


def add_graph_keys(
    df: pd.DataFrame,
    delimiter: str = "|",
    missing: str = "__nan__",
) -> pd.DataFrame:
    """Add recovered graph composites plus the three derived fields."""
    for name, cols in BASE_COMBOS.items():
        if all(col in df.columns for col in cols):
            df[name] = make_graph_key(df, cols, delimiter=delimiter, missing=missing)
    if "id_01" in df.columns:
        df["has_identity"] = df["id_01"].notna().astype("int8")
    elif "DeviceInfo" in df.columns:
        df["has_identity"] = df["DeviceInfo"].notna().astype("int8")
    df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"]).astype("float32")
    df["hour"] = ((df["TransactionDT"] // 3600) % 24).astype("int16")
    df["day"] = (df["TransactionDT"] // 86400).astype("int16")
    return df


def add_base_keys(
    df: pd.DataFrame,
    delimiter: str = "_",
    missing: str = "nan",
) -> pd.DataFrame:
    """Add the base tabular composites and derived fields."""
    for part in (df,):
        part["TransactionAmt_log"] = np.log1p(part["TransactionAmt"]).astype("float32")
        part["TransactionAmt_cents"] = (
            ((part["TransactionAmt"] * 1000) % 1000).round().astype("float32")
        )
        part["hour"] = ((part["TransactionDT"] // 3600) % 24).astype("int16")
        part["day"] = (part["TransactionDT"] // 86400).astype("int16")
        for col in ("P_emaildomain", "R_emaildomain"):
            if col in part.columns:
                part[f"{col}_root"] = (
                    part[col]
                    .astype("string")
                    .str.rsplit(".", n=1)
                    .str[0]
                    .fillna(missing)
                )
        for name, cols in BASE_COMBO_DEFS.items():
            if all(col in part.columns for col in cols):
                part[name] = make_base_key(
                    part, cols, delimiter=delimiter, missing=missing
                )
    return df


def add_cluster_column(holdout: pd.DataFrame) -> pd.DataFrame:
    """Attach the entity-cluster key needed by the bootstrap."""
    out = holdout.copy()
    if not all(col in out.columns for col in BASE_COMBOS["full_card"]):
        out["full_card"] = out["TransactionID"].astype("string")
    else:
        out = add_graph_keys(out)
    return out
