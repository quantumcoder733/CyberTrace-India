"""Read-only data-quality profiles built on the existing EDA quality analyzer."""

from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.config import (
    DATA_QUALITY_REPORT_PATH,
    EDA_TABLES_DIR,
)
from src.dashboard.dataset_catalog import load_csv_dataset
from src.eda.data_quality import profile_data_quality


@st.cache_data(show_spinner=False)
def get_dataset_quality(relative_path: str) -> dict[str, Any]:
    """Return read-only quality indicators for one CSV catalog entry."""
    data = load_csv_dataset(relative_path)
    return calculate_dataset_quality(data, relative_path)


def calculate_dataset_quality(
    data: pd.DataFrame,
    dataset_name: str,
) -> dict[str, Any]:
    """Call the shared EDA profiler with applicable date and month columns."""
    date_column = (
        "date_raw"
        if "date_raw" in data.columns
        else "date"
        if "date" in data.columns
        else None
    )
    month_column = "month" if "month" in data.columns else None
    return profile_data_quality(
        data,
        dataset_name=dataset_name,
        date_column=date_column,
        month_column=month_column,
    )


def quality_comparison_row(
    relative_path: str,
    category: str,
    quality: dict[str, Any],
) -> dict[str, Any]:
    """Format comparable signals while retaining N/A for inapplicable checks."""
    rows = int(quality["rows"])
    columns = int(quality["columns"])
    cell_count = rows * columns
    date_check_available = quality["date_column"] is not None
    month_check_available = "month" in quality["missingness"]["column"].tolist()
    mismatch_available = date_check_available and month_check_available
    invalid_month_available = month_check_available and not date_check_available
    duplicate_rows = int(quality["exact_duplicate_rows_keep_all"])
    return {
        "dataset": relative_path,
        "category": category,
        "rows": rows,
        "columns": columns,
        "missing_cells": int(quality["missing_cells"]),
        "missing_pct_of_cells": (
            float(quality["missing_cells"] / cell_count * 100)
            if cell_count
            else None
        ),
        "duplicate_rows_in_groups": duplicate_rows,
        "duplicate_pct_of_rows": (
            float(duplicate_rows / rows * 100) if rows else None
        ),
        "invalid_nonempty_dates": (
            int(quality["invalid_nonempty_dates"]) if date_check_available else None
        ),
        "date_month_mismatch_rows": (
            int(quality["date_month_mismatch_rows"]) if mismatch_available else None
        ),
        "invalid_nonempty_months": (
            int(quality["invalid_nonempty_months"])
            if invalid_month_available
            else None
        ),
    }


@st.cache_data(show_spinner=False)
def load_eda_quality_summary() -> pd.DataFrame | None:
    """Load the historical EDA quality table when it exists."""
    path = EDA_TABLES_DIR / "data_quality_summary.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_quality_report_findings() -> tuple[str, ...] | None:
    """Extract focused findings from the existing cleaning report, not its stale scope text."""
    if not DATA_QUALITY_REPORT_PATH.is_file():
        return None
    report = DATA_QUALITY_REPORT_PATH.read_text(encoding="utf-8")
    patterns = (
        "Rows removed:",
        "Exact duplicate rows before cleaning:",
        "Invalid non-empty dates after parsing:",
        "Invalid non-empty `priority` values after numeric parsing:",
        "`month` values inconsistent with parsed `date`:",
        "The 1.5×IQR rule flags",
    )
    findings = []
    for line in report.splitlines():
        text = line.strip()
        if text.startswith("- ") and any(pattern in text for pattern in patterns):
            findings.append(text[2:])
        elif text.startswith("The 1.5×IQR rule flags"):
            findings.append(text)
    return tuple(findings)
