"""Reusable numeric, categorical, grouped, crosstab, and correlation summaries."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.eda._common import category_frequency, multi_value_frequency, safe_stem, write_table


def summarize_numeric(
    data: pd.DataFrame,
    columns: list[str] | None = None,
    dataset_name: str = "dataset",
) -> pd.DataFrame:
    """Return mean, median, mode, dispersion, range, quartiles, and IQR."""
    if columns is None:
        columns = [
            str(column)
            for column in data.select_dtypes(include=[np.number]).columns
            if not pd.api.types.is_bool_dtype(data[column].dtype)
        ]
    rows = []
    for column in columns:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        if values.empty:
            continue
        modes = values.mode().tolist()
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        rows.append(
            {
                "dataset": dataset_name,
                "column": column,
                "count": int(values.size),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "mode": "; ".join(str(value) for value in modes),
                "mode_count": len(modes),
                "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                "variance": float(values.var(ddof=1)) if len(values) > 1 else np.nan,
                "minimum": float(values.min()),
                "q1": q1,
                "q3": q3,
                "maximum": float(values.max()),
                "iqr": q3 - q1,
                "skewness": float(values.skew()) if len(values) > 2 else np.nan,
                "kurtosis": float(values.kurt()) if len(values) > 3 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def frequency_distributions(
    data: pd.DataFrame,
    categorical_columns: list[str],
    multi_value_columns: list[str] | None = None,
    id_column: str = "article_id",
) -> dict[str, pd.DataFrame]:
    """Return independent frequency tables for scalar and multi-value fields."""
    tables = {
        column: category_frequency(data, column, id_column=id_column)
        for column in categorical_columns
        if column in data
    }
    for column in multi_value_columns or []:
        if column in data:
            tables[column] = multi_value_frequency(data, column, id_column=id_column)
    return tables


def grouped_numeric_summary(
    data: pd.DataFrame,
    group_column: str,
    numeric_column: str,
) -> pd.DataFrame:
    """Summarize one numeric variable by one categorical grouping variable."""
    if group_column not in data or numeric_column not in data:
        return pd.DataFrame()
    rows = data[[group_column, numeric_column]].copy()
    rows[numeric_column] = pd.to_numeric(rows[numeric_column], errors="coerce")
    rows = rows.dropna()
    if rows.empty:
        return pd.DataFrame()
    return (
        rows.groupby(group_column, observed=True)[numeric_column]
        .agg(count="count", mean="mean", median="median", standard_deviation="std", minimum="min", maximum="max")
        .reset_index()
    )


def crosstab(
    data: pd.DataFrame,
    row_column: str,
    column_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return counts and row-normalized percentages for a categorical pair."""
    if row_column not in data or column_column not in data:
        return pd.DataFrame(), pd.DataFrame()
    rows = data[[row_column, column_column]].dropna().astype("string")
    return (
        pd.crosstab(rows[row_column], rows[column_column]),
        pd.crosstab(rows[row_column], rows[column_column], normalize="index"),
    )


def save_statistical_tables(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path,
    dataset_name: str,
) -> list[Path]:
    """Save a collection of summaries under deterministic dataset-specific names."""
    paths = []
    for name, table in tables.items():
        if table.empty:
            continue
        paths.append(
            write_table(
                table,
                Path(output_dir) / f"{safe_stem(dataset_name)}_{safe_stem(name)}.csv",
            )
        )
    return paths


def statistical_summary_note(data: pd.DataFrame) -> dict[str, Any]:
    """Return compact facts about numeric/categorical coverage."""
    return {
        "numeric_columns": [
            str(column)
            for column in data.select_dtypes(include=[np.number]).columns
            if not pd.api.types.is_bool_dtype(data[column].dtype)
        ],
        "categorical_columns": [
            str(column)
            for column in data.select_dtypes(include=["object", "string", "category"]).columns
        ],
        "interpretation": "Descriptive statistics summarize this table only; they do not imply causation.",
    }
