"""Read-only, dataset-agnostic helpers for the Advanced EDA dashboard."""

from typing import Any, Literal

import numpy as np
import pandas as pd

from src.dashboard.dataset_catalog import categorical_distribution
from src.eda.statistical_summary import (
    crosstab,
    grouped_numeric_summary,
    summarize_numeric,
)


TimeFrequency = Literal["month", "year"]
NumericAggregation = Literal["sum", "mean", "median"]
_DATE_COLUMN_NAMES = {
    "date",
    "date_raw",
    "publication_date",
    "timestamp",
    "as_of_date",
    "month",
}


def numeric_columns(data: pd.DataFrame) -> list[str]:
    """Return observed numeric fields, excluding booleans and empty columns."""
    return [
        str(column)
        for column in data.select_dtypes(include=["number"]).columns
        if not pd.api.types.is_bool_dtype(data[column].dtype)
        and data[column].notna().any()
    ]


def categorical_columns(data: pd.DataFrame) -> list[str]:
    """Return populated categorical fields, including boolean indicators."""
    date_fields = set(date_columns(data))
    return [
        str(column)
        for column in data.select_dtypes(include=["object", "string", "category", "bool"]).columns
        if data[column].notna().any() and str(column) not in date_fields
    ]


def date_columns(data: pd.DataFrame) -> list[str]:
    """Identify date-like fields by schema name and successful parsing, not guesswork."""
    candidates = []
    for column in data.columns:
        name = str(column).casefold()
        series = data[column]
        is_date_named = (
            name in _DATE_COLUMN_NAMES
            or name.endswith("_date")
            or name.endswith("_timestamp")
            or name.endswith("_at")
        )
        if not is_date_named or pd.api.types.is_numeric_dtype(series.dtype):
            continue
        nonempty = series.notna() & series.astype("string").str.strip().ne("")
        if not nonempty.any():
            continue
        parsed = pd.to_datetime(series, format="mixed", errors="coerce")
        if int(parsed[nonempty].notna().sum()) / int(nonempty.sum()) >= 0.5:
            candidates.append(str(column))
    return candidates


def numerical_summary(data: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Reuse the project's shared EDA statistics for selected numeric columns."""
    available = numeric_columns(data)
    selected = available if columns is None else [column for column in columns if column in available]
    return summarize_numeric(data, selected, dataset_name="selected dataset")


def categorical_summary(
    data: pd.DataFrame,
    column: str,
    *,
    limit: int = 25,
) -> pd.DataFrame:
    """Return source-value frequencies without rewriting categories."""
    if column not in data:
        return pd.DataFrame(columns=["value", "count", "share_pct"])
    return categorical_distribution(data, column, limit=limit)


def iqr_outlier_review(
    data: pd.DataFrame,
    column: str,
) -> tuple[dict[str, float | int] | None, pd.DataFrame]:
    """Flag observations outside Tukey's 1.5×IQR fences without removing rows."""
    if column not in data:
        return None, pd.DataFrame(columns=["source_index", column])
    values = pd.to_numeric(data[column], errors="coerce")
    observed = values.dropna()
    if observed.empty:
        return None, pd.DataFrame(columns=["source_index", column])

    q1 = float(observed.quantile(0.25))
    q3 = float(observed.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = values.lt(lower) | values.gt(upper)
    summary: dict[str, float | int] = {
        "observed_count": int(observed.size),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "outlier_count": int(mask.sum()),
    }
    outliers = pd.DataFrame(
        {
            "source_index": data.index[mask].to_numpy(),
            column: values.loc[mask].to_numpy(),
        }
    )
    return summary, outliers


def numeric_pair_sample(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    *,
    limit: int = 2_500,
) -> pd.DataFrame:
    """Prepare a bounded, deterministic sample for interactive scatter plots."""
    if x_column not in data or y_column not in data or x_column == y_column:
        return pd.DataFrame(columns=[x_column, y_column])
    sample = data[[x_column, y_column]].copy()
    sample[x_column] = pd.to_numeric(sample[x_column], errors="coerce")
    sample[y_column] = pd.to_numeric(sample[y_column], errors="coerce")
    sample = sample.dropna()
    if len(sample) > limit:
        sample = sample.sample(n=limit, random_state=42)
    return sample


def grouped_numeric_statistics(
    data: pd.DataFrame,
    group_column: str,
    numeric_column: str,
    *,
    group_limit: int = 20,
) -> pd.DataFrame:
    """Summarize a numeric field for the most frequent observed groups."""
    if group_column not in data or numeric_column not in data:
        return pd.DataFrame()
    top_groups = data[group_column].value_counts(dropna=True).head(group_limit).index
    subset = data.loc[data[group_column].isin(top_groups), [group_column, numeric_column]]
    return grouped_numeric_summary(subset, group_column, numeric_column)


def categorical_crosstab(
    data: pd.DataFrame,
    row_column: str,
    column_column: str,
    *,
    category_limit: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create bounded count and row-share tables for two categorical fields."""
    if row_column not in data or column_column not in data or row_column == column_column:
        return pd.DataFrame(), pd.DataFrame()
    complete = data[[row_column, column_column]].dropna()
    row_values = complete[row_column].value_counts().head(category_limit).index
    column_values = complete[column_column].value_counts().head(category_limit).index
    bounded = complete.loc[
        complete[row_column].isin(row_values)
        & complete[column_column].isin(column_values)
    ]
    return crosstab(bounded, row_column, column_column)


def numeric_pivot_table(
    data: pd.DataFrame,
    row_column: str,
    column_column: str,
    numeric_column: str,
    *,
    aggregation: NumericAggregation = "mean",
    category_limit: int = 15,
) -> pd.DataFrame:
    """Build a bounded numeric pivot table from the selected dataset only."""
    if (
        row_column not in data
        or column_column not in data
        or numeric_column not in data
        or row_column == column_column
    ):
        return pd.DataFrame()
    row_values = data[row_column].value_counts(dropna=True).head(category_limit).index
    column_values = data[column_column].value_counts(dropna=True).head(category_limit).index
    subset = data.loc[
        data[row_column].isin(row_values) & data[column_column].isin(column_values),
        [row_column, column_column, numeric_column],
    ].copy()
    subset[numeric_column] = pd.to_numeric(subset[numeric_column], errors="coerce")
    subset = subset.dropna(subset=[row_column, column_column, numeric_column])
    if subset.empty:
        return pd.DataFrame()
    return pd.pivot_table(
        subset,
        index=row_column,
        columns=column_column,
        values=numeric_column,
        aggfunc=aggregation,
        observed=True,
    )


def correlation_matrix(
    data: pd.DataFrame,
    columns: list[str],
    *,
    method: Literal["pearson", "spearman"] = "pearson",
) -> pd.DataFrame:
    """Calculate pairwise correlations for the selected numeric columns only."""
    available = [column for column in columns if column in numeric_columns(data)]
    if len(available) < 2:
        return pd.DataFrame(index=available, columns=available, dtype="float64")
    return data[available].apply(pd.to_numeric, errors="coerce").corr(method=method)


def aggregate_time_series(
    data: pd.DataFrame,
    date_column: str,
    *,
    frequency: TimeFrequency,
    start_date: Any | None = None,
    end_date: Any | None = None,
    numeric_column: str | None = None,
    aggregation: NumericAggregation = "sum",
) -> tuple[pd.DataFrame, int]:
    """Aggregate one dataset by valid dates and report rejected non-empty dates."""
    output_columns = ["period", "record_count"]
    if numeric_column:
        output_columns.append(f"{aggregation}_{numeric_column}")
    if date_column not in data:
        return pd.DataFrame(columns=output_columns), 0

    parsed = pd.to_datetime(data[date_column], format="mixed", errors="coerce")
    nonempty = data[date_column].notna() & data[date_column].astype("string").str.strip().ne("")
    invalid_count = int((nonempty & parsed.isna()).sum())
    keep = parsed.notna()
    if start_date is not None:
        keep &= parsed.dt.normalize().ge(pd.Timestamp(start_date).normalize())
    if end_date is not None:
        keep &= parsed.dt.normalize().le(pd.Timestamp(end_date).normalize())

    selected = data.loc[keep].copy()
    selected["_parsed_date"] = parsed.loc[keep]
    period_format = "%Y-%m" if frequency == "month" else "%Y"
    selected["period"] = selected["_parsed_date"].dt.strftime(period_format)
    if selected.empty:
        return pd.DataFrame(columns=output_columns), invalid_count

    result = selected.groupby("period", sort=True).size().rename("record_count").to_frame()
    if numeric_column and numeric_column in selected:
        values = pd.to_numeric(selected[numeric_column], errors="coerce")
        selected["_numeric_value"] = values
        aggregate = getattr(
            selected.groupby("period", sort=True)["_numeric_value"],
            aggregation,
        )()
        result[f"{aggregation}_{numeric_column}"] = aggregate
    return result.reset_index(), invalid_count


def missingness_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate missing counts and percentages without filling any values."""
    if not len(data.columns):
        return pd.DataFrame(columns=["column", "missing_count", "missing_pct"])
    counts = data.isna().sum()
    return pd.DataFrame(
        {
            "column": counts.index.astype(str),
            "missing_count": counts.to_numpy(dtype="int64"),
            "missing_pct": (
                counts.to_numpy(dtype="float64") / len(data) * 100
                if len(data)
                else np.zeros(len(data.columns), dtype="float64")
            ),
        }
    )


def duplicate_summary(data: pd.DataFrame) -> dict[str, int | float]:
    """Report exact duplicates with both keep-all and beyond-first conventions."""
    duplicate_keep_all = int(data.duplicated(keep=False).sum())
    duplicate_beyond_first = int(data.duplicated().sum())
    return {
        "duplicate_rows_keep_all": duplicate_keep_all,
        "duplicate_rows_beyond_first": duplicate_beyond_first,
        "duplicate_pct_of_rows": (
            duplicate_keep_all / len(data) * 100 if len(data) else 0.0
        ),
    }


def discretize_numeric_column(
    data: pd.DataFrame,
    column: str,
    *,
    bins: int = 5,
) -> pd.DataFrame:
    """Create a temporary binned view; the source DataFrame is never changed."""
    if column not in data:
        return pd.DataFrame(columns=["bin", "count"])
    values = pd.to_numeric(data[column], errors="coerce")
    if values.dropna().nunique() < 2:
        return pd.DataFrame(columns=["bin", "count"])
    categories = pd.cut(values, bins=bins, duplicates="drop", include_lowest=True)
    counts = categories.value_counts(sort=False, dropna=True)
    result = counts.rename_axis("bin").rename("count").reset_index()
    result["bin"] = result["bin"].astype(str)
    return result


def replacement_frequency_comparison(
    data: pd.DataFrame,
    column: str,
    source_value: Any,
    replacement_value: str,
) -> pd.DataFrame:
    """Compare category counts before/after a replacement on a temporary copy."""
    if column not in data:
        return pd.DataFrame(columns=["value", "before_count", "after_count"])
    before = data[column].astype("string").value_counts(dropna=False)
    copied = data[[column]].copy()
    copied[column] = copied[column].replace(source_value, replacement_value)
    after = copied[column].astype("string").value_counts(dropna=False)
    values = before.index.union(after.index)
    result = pd.DataFrame(
        {
            "value": values.astype("string"),
            "before_count": before.reindex(values, fill_value=0).to_numpy(),
            "after_count": after.reindex(values, fill_value=0).to_numpy(),
        }
    )
    return result.sort_values(["after_count", "value"], ascending=[False, True])
