"""Shared, non-destructive helpers for EDA modules."""

from pathlib import Path
import re
from typing import Any

import pandas as pd


def safe_stem(value: str) -> str:
    """Return a filesystem-safe name for a dataset or column."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()


def write_table(frame: pd.DataFrame, output_path: str | Path) -> Path:
    """Write one analysis table without changing its input frame."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def article_keys(data: pd.DataFrame, id_column: str = "article_id") -> pd.Series:
    """Build stable per-record keys, falling back to row position for missing IDs."""
    row_keys = pd.Series(
        [f"row:{position}" for position in range(len(data))],
        index=data.index,
        dtype="string",
    )
    if id_column not in data.columns:
        return row_keys

    identifiers = data[id_column].astype("string")
    valid = identifiers.notna() & identifiers.str.strip().ne("")
    return row_keys.where(~valid, "article:" + identifiers)


def multi_value_frequency(
    data: pd.DataFrame,
    column: str,
    id_column: str = "article_id",
) -> pd.DataFrame:
    """Count semicolon-delimited values once per distinct article/record."""
    if column not in data.columns:
        return pd.DataFrame(columns=["value", "article_count"])

    values = data[column].astype("string")
    keys = article_keys(data, id_column=id_column)
    rows = pd.DataFrame({"record_key": keys, "value": values}, index=data.index)
    rows["value"] = rows["value"].str.split(";")
    rows = rows.explode("value")
    rows["value"] = rows["value"].astype("string").str.strip().str.lower()
    rows = rows.loc[rows["value"].notna() & rows["value"].ne("")]
    rows = rows.drop_duplicates(["record_key", "value"])
    result = (
        rows.groupby("value", as_index=False, dropna=True)["record_key"]
        .nunique()
        .rename(columns={"record_key": "article_count"})
        .sort_values(["article_count", "value"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return result


def category_frequency(
    data: pd.DataFrame,
    column: str,
    id_column: str = "article_id",
) -> pd.DataFrame:
    """Count categorical labels by unique article/record, excluding missing labels."""
    if column not in data.columns:
        return pd.DataFrame(columns=["value", "article_count"])

    rows = pd.DataFrame(
        {
            "record_key": article_keys(data, id_column=id_column),
            "value": data[column].astype("string").str.strip().str.lower(),
        },
        index=data.index,
    )
    rows = rows.loc[rows["value"].notna() & rows["value"].ne("")]
    result = (
        rows.drop_duplicates(["record_key", "value"])
        .groupby("value", as_index=False)["record_key"]
        .nunique()
        .rename(columns={"record_key": "article_count"})
        .sort_values(["article_count", "value"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return result


def json_safe(value: Any) -> Any:
    """Convert common Pandas/NumPy scalar values into JSON-friendly values."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value
