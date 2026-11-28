"""Qualification-preserving inspection of I4C financial-fraud aggregates."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.eda._common import write_table


REQUIRED_COLUMNS = {
    "period_start_year",
    "period_end_year",
    "as_of_date",
    "source_system",
    "measure",
    "value",
    "value_unit",
    "qualifier",
    "currency",
    "source_text",
    "source_url",
}


def analyze_i4c_aggregates(
    data: pd.DataFrame,
    tables_dir: str | Path,
) -> dict[str, Any]:
    """Preserve each statement's measure, period, unit, qualifier, and attribution."""
    missing_columns = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing_columns:
        raise ValueError(
            "I4C aggregate table is missing required columns: "
            + ", ".join(missing_columns)
        )
    result = data.copy(deep=True)
    result["interpretation"] = (
        "Qualified administrative aggregate; not interchangeable with NCRB cases."
    )
    output = write_table(result, Path(tables_dir) / "i4c_qualified_aggregate_statements.csv")
    has_annual_series = (
        result["period_start_year"].notna()
        & result["period_end_year"].notna()
        & result["period_start_year"].eq(result["period_end_year"])
    ).any()
    return {
        "table": result,
        "output_path": output,
        "annual_series_available": bool(has_annual_series),
        "plot_generated": False,
        "note": (
            "No annual time series is manufactured. The aggregate statements keep their "
            "reported period/as-of date, qualifier, units, and source wording. Measures with "
            "different units are not placed on one shared scale."
        ),
    }
