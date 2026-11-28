"""Fail-closed structural and arithmetic checks for the official NCRB tables."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.eda._common import write_table
from src.eda.statistical_summary import summarize_numeric


YEAR_COLUMNS = [f"cases_{year}" for year in range(2020, 2025)]
JURISDICTION_TYPES = {"State", "Union Territory"}
def validate_ncrb_tables(
    state_data: pd.DataFrame,
    crime_data: pd.DataFrame,
    tables_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate jurisdiction coverage, unique labels, and published arithmetic."""
    required_state = {"state_ut", "region_type", *YEAR_COLUMNS}
    required_crime = {"crime_head", "record_type", *YEAR_COLUMNS}
    missing_state = sorted(required_state - set(state_data.columns))
    missing_crime = sorted(required_crime - set(crime_data.columns))
    if missing_state or missing_crime:
        raise ValueError(
            "NCRB table schema is incomplete. "
            f"State/UT missing: {missing_state}; crime-head missing: {missing_crime}"
        )

    jurisdictions = state_data.loc[state_data["region_type"].isin(JURISDICTION_TYPES)]
    if len(jurisdictions) != 36 or jurisdictions["state_ut"].nunique() != 36:
        raise ValueError(
            "NCRB jurisdiction coverage check failed: expected 36 unique State/UT rows."
        )
    if jurisdictions["state_ut"].duplicated().any():
        raise ValueError("Duplicate State/UT entries found in the NCRB state table.")

    checks: list[dict[str, Any]] = []
    for year_column in YEAR_COLUMNS:
        for region_type in ("State", "Union Territory"):
            expected_type = f"Official total - {region_type}s" if region_type == "State" else "Official total - Union Territories"
            reported_rows = state_data.loc[
                state_data["region_type"].eq(expected_type), year_column
            ]
            observed = pd.to_numeric(
                jurisdictions.loc[jurisdictions["region_type"].eq(region_type), year_column],
                errors="coerce",
            )
            calculated = float(observed.sum(min_count=1))
            reported = float(pd.to_numeric(reported_rows, errors="coerce").iloc[0]) if len(reported_rows) == 1 else float("nan")
            checks.append(
                {
                    "table": "state_wise",
                    "year": year_column.removeprefix("cases_"),
                    "check": f"{region_type} jurisdiction sum",
                    "calculated_value": calculated,
                    "published_value": reported,
                    "matches": calculated == reported,
                }
            )

        all_india_rows = state_data.loc[
            state_data["region_type"].eq("Official total - All India"), year_column
        ]
        state_total_rows = state_data.loc[
            state_data["region_type"].eq("Official total - States"), year_column
        ]
        ut_total_rows = state_data.loc[
            state_data["region_type"].eq("Official total - Union Territories"), year_column
        ]
        reported_all = (
            float(pd.to_numeric(all_india_rows, errors="coerce").iloc[0])
            if len(all_india_rows) == 1
            else float("nan")
        )
        subtotal_sum = (
            float(pd.to_numeric(state_total_rows, errors="coerce").iloc[0])
            + float(pd.to_numeric(ut_total_rows, errors="coerce").iloc[0])
            if len(state_total_rows) == 1 and len(ut_total_rows) == 1
            else float("nan")
        )
        checks.append(
            {
                "table": "state_wise",
                "year": year_column.removeprefix("cases_"),
                "check": "State + UT subtotals equal All India",
                "calculated_value": subtotal_sum,
                "published_value": reported_all,
                "matches": subtotal_sum == reported_all,
            }
        )

    crime_details = crime_data.loc[crime_data["record_type"].eq("Crime head")]
    if crime_details["crime_head"].duplicated().any():
        raise ValueError("Duplicate crime-head entries found in the NCRB table.")
    if crime_details["crime_head"].nunique() != 31:
        raise ValueError("NCRB crime-head coverage check failed: expected 31 unique entries.")
    for year_column in YEAR_COLUMNS:
        section_rows = crime_data.loc[
            crime_data["record_type"].eq("Section subtotal"), year_column
        ]
        all_rows = crime_data.loc[
            crime_data["record_type"].eq("Official total - All India"), year_column
        ]
        section_values = pd.to_numeric(section_rows, errors="coerce")
        if section_values.isna().any() or len(all_rows) != 1:
            matches = False
            section_total = float("nan")
            published_total = float("nan")
        else:
            section_total = float(section_values.sum())
            published_total = float(pd.to_numeric(all_rows, errors="coerce").iloc[0])
            matches = section_total == published_total
        checks.append(
            {
                "table": "crime_heads",
                "year": year_column.removeprefix("cases_"),
                "check": "Section subtotals equal All India",
                "calculated_value": section_total,
                "published_value": published_total,
                "matches": matches,
            }
        )

    check_table = pd.DataFrame(checks)
    if tables_dir is not None:
        write_table(check_table, Path(tables_dir) / "ncrb_table_reconciliation.csv")
    failures = check_table.loc[~check_table["matches"]]
    if not failures.empty:
        raise ValueError(
            "NCRB table reconciliation failed; inspect ncrb_table_reconciliation.csv. "
            + failures.to_string(index=False)
        )
    return {
        "checks": check_table,
        "jurisdiction_count": int(len(jurisdictions)),
        "crime_head_count": int(crime_details["crime_head"].nunique()),
        "all_checks_passed": True,
    }


def analyze_ncrb_sources(
    state_data: pd.DataFrame,
    crime_data: pd.DataFrame,
    tables_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate official totals and summarize only detail/jurisdiction rows."""
    validation = validate_ncrb_tables(state_data, crime_data, tables_dir)
    jurisdictions = state_data.loc[state_data["region_type"].isin(JURISDICTION_TYPES)]
    crime_details = crime_data.loc[crime_data["record_type"].eq("Crime head")]
    state_numeric = [
        *YEAR_COLUMNS,
        "population_2024_lakhs",
        "crime_rate_2024_per_lakh",
        "chargesheeting_rate_2024",
    ]
    state_summary = summarize_numeric(
        jurisdictions,
        [column for column in state_numeric if column in jurisdictions],
        dataset_name="NCRB State/UT jurisdiction rows",
    )
    crime_summary = summarize_numeric(
        crime_details,
        YEAR_COLUMNS,
        dataset_name="NCRB crime-head detail rows",
    )
    if tables_dir is not None:
        write_table(
            state_summary,
            Path(tables_dir) / "ncrb_state_jurisdiction_numeric_summary.csv",
        )
        write_table(
            crime_summary,
            Path(tables_dir) / "ncrb_crime_head_numeric_summary.csv",
        )
    return {
        **validation,
        "state_numeric_summary": state_summary,
        "crime_head_numeric_summary": crime_summary,
    }
