"""Missingness, duplicate, date-consistency, and review-only outlier analysis."""

from typing import Any

import numpy as np
import pandas as pd

from src.data_validator import get_duplicate_counts
from src.eda.visualization import plot_missingness, plot_numeric_distribution


def _categorical_formatting_flags(data: pd.DataFrame) -> pd.DataFrame:
    ignored = {"article_id", "api_url", "source_url", "doi", "date_raw"}
    rows = []
    for column in data.select_dtypes(include=["object", "string", "category"]).columns:
        if str(column).lower() in ignored:
            continue
        raw = data[column].dropna().astype("string")
        if raw.empty:
            continue
        normalized = raw.str.strip().str.replace(r"\s+", " ", regex=True)
        canonical = normalized.str.casefold()
        variant_counts = pd.DataFrame(
            {"canonical": canonical, "raw": normalized}
        ).groupby("canonical", dropna=True)["raw"].nunique()
        variants = variant_counts.loc[variant_counts > 1]
        rows.append(
            {
                "column": str(column),
                "outer_whitespace_rows": int(raw.ne(raw.str.strip()).sum()),
                "repeated_internal_whitespace_rows": int(
                    raw.str.contains(r"\s{2,}", regex=True).sum()
                ),
                "case_variant_groups": int(len(variants)),
                "case_variant_examples": "; ".join(variants.index.astype(str).tolist()[:5]),
            }
        )
    return pd.DataFrame(rows)


def profile_data_quality(
    data: pd.DataFrame,
    dataset_name: str = "dataset",
    date_column: str | None = None,
    month_column: str | None = None,
    outlier_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Profile quality signals without dropping records or imputing values."""
    missingness = pd.DataFrame(
        {
            "column": [str(column) for column in data.columns],
            "missing_count": [int(data[column].isna().sum()) for column in data.columns],
            "missing_pct": [
                float(data[column].isna().mean() * 100) if len(data) else 0.0
                for column in data.columns
            ],
        }
    )

    exact_duplicate_extra = data.duplicated(keep="first")
    duplicate_counts = get_duplicate_counts(data)

    invalid_date_values = 0
    invalid_month_values = 0
    date_month_mismatch = 0
    valid_date_rows = 0
    if date_column and date_column in data.columns:
        raw_dates = data["date_raw"] if "date_raw" in data.columns else data[date_column]
        parsed_dates = pd.to_datetime(raw_dates, format="mixed", errors="coerce")
        non_empty_dates = raw_dates.notna() & raw_dates.astype("string").str.strip().ne("")
        invalid_date_values = int((non_empty_dates & parsed_dates.isna()).sum())
        valid_date_rows = int(parsed_dates.notna().sum())
        if month_column and month_column in data.columns:
            source_month = data[month_column].astype("string").str.strip()
            parsed_month = parsed_dates.dt.strftime("%Y-%m").astype("string")
            comparable = parsed_dates.notna() & source_month.notna() & source_month.ne("")
            date_month_mismatch = int(
                (comparable & source_month.ne(parsed_month)).sum()
            )
    elif "month" in data.columns:
        months = data["month"].astype("string").str.strip()
        parsed_months = pd.to_datetime(months, format="%Y-%m", errors="coerce")
        non_empty_months = months.notna() & months.ne("")
        invalid_month_values = int((non_empty_months & parsed_months.isna()).sum())

    selected_outliers = outlier_columns
    if selected_outliers is None:
        selected_outliers = [
            str(column)
            for column in data.select_dtypes(include=[np.number]).columns
            if not pd.api.types.is_bool_dtype(data[column].dtype)
        ]
    outliers: list[dict[str, Any]] = []
    for column in selected_outliers:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        if len(values) < 4:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        outliers.append(
            {
                "column": column,
                "method": "1.5 x IQR review flag",
                "observed_count": int(len(values)),
                "flagged_count": count,
                "q1": q1,
                "q3": q3,
                "iqr": float(iqr),
                "lower_fence": float(lower),
                "upper_fence": float(upper),
                "interpretation": "Review only; not evidence of invalidity and not removed.",
            }
        )

    row_completeness = (
        data.notna().mean(axis=1)
        if len(data.columns)
        else pd.Series(0.0, index=data.index, dtype="float64")
    )
    categorical_formatting = _categorical_formatting_flags(data)
    return {
        "dataset": dataset_name,
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "missing_cells": int(data.isna().sum().sum()),
        "completeness_pct": (
            float(data.notna().to_numpy().mean() * 100) if data.size else 100.0
        ),
        "row_completeness_min_pct": (
            float(row_completeness.min() * 100) if len(row_completeness) else 100.0
        ),
        "row_completeness_median_pct": (
            float(row_completeness.median() * 100) if len(row_completeness) else 100.0
        ),
        "exact_duplicate_rows_keep_all": duplicate_counts["exact_duplicate_rows"],
        "exact_duplicate_rows_beyond_first": int(exact_duplicate_extra.sum()),
        "duplicate_id_rows_keep_all": duplicate_counts["duplicate_article_id_rows"],
        "date_column": date_column,
        "valid_date_rows": valid_date_rows,
        "invalid_nonempty_dates": invalid_date_values,
        "invalid_nonempty_months": invalid_month_values,
        "date_month_mismatch_rows": date_month_mismatch,
        "missingness": missingness,
        "categorical_formatting": categorical_formatting,
        "outliers": outliers,
    }


def save_quality_visualizations(
    quality: dict[str, Any],
    data: pd.DataFrame,
    output_dir: str,
    prefix: str,
    plot_outliers: bool = True,
) -> list[str]:
    """Save focused missingness and numeric review plots for one dataset."""
    paths: list[str] = []
    missing_path = plot_missingness(
        quality["missingness"],
        f"{output_dir}/{prefix}_missingness.png",
        f"{quality['dataset']}: missing values by column",
    )
    if missing_path:
        paths.append(str(missing_path))

    if plot_outliers:
        for item in quality["outliers"]:
            for path in plot_numeric_distribution(
                data[item["column"]],
                output_dir,
                f"{prefix}_{item['column']}",
                f"{quality['dataset']} — {item['column']}",
            ):
                paths.append(str(path))
    return paths
