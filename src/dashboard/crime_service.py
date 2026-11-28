"""Source-validated NCRB filtering and descriptive calculations for the dashboard."""

import re
from typing import Any

import pandas as pd

from src.dashboard.data_service import (
    ALL_INDIA_REGION_TYPE,
    JURISDICTION_REGION_TYPES,
    get_ncrb_all_india_trend,
    get_ncrb_jurisdiction_comparison,
)


YEAR_COLUMN = re.compile(r"^cases_(\d{4})$")


def available_crime_years(state_data: pd.DataFrame) -> list[int]:
    """Return years present in the official State/UT source columns."""
    years = [
        int(match.group(1))
        for column in state_data.columns
        if (match := YEAR_COLUMN.fullmatch(str(column))) is not None
    ]
    return sorted(years)


def national_case_series(state_data: pd.DataFrame) -> pd.DataFrame:
    """Reuse the validated All India series builder from the overview data service."""
    return get_ncrb_all_india_trend(state_data)


def national_year_metrics(
    state_data: pd.DataFrame,
    crime_data: pd.DataFrame,
    year: int,
) -> dict[str, Any]:
    """Collect published national totals and year-over-year change for one year."""
    trend = national_case_series(state_data)
    selected = trend.loc[trend["year"].eq(year)]
    if selected.empty:
        return {
            "year": year,
            "registered_cases": None,
            "year_over_year_change_pct": None,
        }
    row = selected.iloc[0]
    head_totals = crime_data.loc[
        crime_data["record_type"].eq("Official total - All India"),
        f"cases_{year}",
    ]
    if len(head_totals) != 1:
        raise ValueError("NCRB crime-head table must contain one All India total.")
    if int(pd.to_numeric(head_totals.iloc[0], errors="coerce")) != int(
        row["registered_cases"]
    ):
        raise ValueError(f"NCRB totals do not reconcile for {year}.")
    return {
        "year": year,
        "registered_cases": int(row["registered_cases"]),
        "year_over_year_change_pct": (
            float(row["year_over_year_change_pct"])
            if pd.notna(row["year_over_year_change_pct"])
            else None
        ),
    }


def state_case_ranking(
    state_data: pd.DataFrame,
    year: int,
    selected_states: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Rank actual State/UT rows for one year; omit official subtotal rows."""
    ranking = get_ncrb_jurisdiction_comparison(state_data, year, limit=36)
    if ranking.empty:
        return pd.DataFrame(
            columns=[
                "state_ut",
                "region_type",
                "registered_cases",
                "population_2024_lakhs",
                "crime_rate_2024_per_lakh",
                "chargesheeting_rate_2024",
            ]
        )
    if selected_states:
        ranking = ranking.loc[ranking["state_ut"].isin(selected_states)]
    return ranking.sort_values(
        ["registered_cases", "state_ut"],
        ascending=[False, True],
    ).reset_index(drop=True)


def state_case_change(
    state_data: pd.DataFrame,
    start_year: int,
    end_year: int,
    selected_states: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Compare counts across selected years; percent change is undefined at zero base."""
    start_column = f"cases_{start_year}"
    end_column = f"cases_{end_year}"
    expected = {"state_ut", "region_type", start_column, end_column}
    missing = expected - set(state_data.columns)
    if missing:
        return pd.DataFrame(
            columns=[
                "state_ut",
                "region_type",
                "start_year_cases",
                "end_year_cases",
                "change_cases",
                "change_pct",
            ]
        )
    rows = state_data.loc[
        state_data["region_type"].isin(JURISDICTION_REGION_TYPES),
        ["state_ut", "region_type", start_column, end_column],
    ].copy()
    if selected_states:
        rows = rows.loc[rows["state_ut"].isin(selected_states)]
    rows["start_year_cases"] = pd.to_numeric(rows.pop(start_column), errors="coerce")
    rows["end_year_cases"] = pd.to_numeric(rows.pop(end_column), errors="coerce")
    rows = rows.dropna(subset=["start_year_cases", "end_year_cases"])
    rows["change_cases"] = rows["end_year_cases"] - rows["start_year_cases"]
    rows["change_pct"] = (
        rows["change_cases"] / rows["start_year_cases"].where(rows["start_year_cases"].ne(0)) * 100
    )
    return rows.sort_values(
        ["change_pct", "change_cases"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)


def available_crime_heads(crime_data: pd.DataFrame) -> list[str]:
    """Return only named source detail categories, never section subtotals."""
    detail = crime_data.loc[crime_data["record_type"].eq("Crime head"), "crime_head"]
    return sorted(detail.dropna().astype(str).unique().tolist())


def crime_head_distribution(
    crime_data: pd.DataFrame,
    year: int,
    selected_heads: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Return source crime-head rows for a year, retaining unavailable source values."""
    column = f"cases_{year}"
    if column not in crime_data:
        return pd.DataFrame(
            columns=["crime_head", "record_type", "registered_cases"]
        )
    details = crime_data.loc[
        crime_data["record_type"].eq("Crime head"),
        ["crime_head", "record_type", column],
    ].copy()
    details["registered_cases"] = pd.to_numeric(details.pop(column), errors="coerce")
    if selected_heads:
        details = details.loc[details["crime_head"].isin(selected_heads)]
    return details.sort_values(
        "registered_cases",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)


def crime_head_trends(
    crime_data: pd.DataFrame,
    selected_heads: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Melt available detail-category counts across years without filling source dashes."""
    years = [
        (int(match.group(1)), str(column))
        for column in crime_data.columns
        if (match := YEAR_COLUMN.fullmatch(str(column))) is not None
    ]
    if not years or not selected_heads:
        return pd.DataFrame(columns=["crime_head", "year", "registered_cases"])
    details = crime_data.loc[
        crime_data["record_type"].eq("Crime head"),
        ["crime_head", *[column for _, column in years]],
    ].copy()
    details = details.loc[details["crime_head"].isin(selected_heads)]
    if details.empty:
        return pd.DataFrame(columns=["crime_head", "year", "registered_cases"])
    long = details.melt(
        id_vars="crime_head",
        var_name="year_column",
        value_name="registered_cases",
    )
    long["year"] = long["year_column"].str.removeprefix("cases_").astype("int64")
    long["registered_cases"] = pd.to_numeric(long["registered_cases"], errors="coerce")
    return long.dropna(subset=["registered_cases"]).drop(
        columns="year_column"
    ).sort_values(["crime_head", "year"]).reset_index(drop=True)


def detail_total_completeness(
    state_data: pd.DataFrame,
    crime_data: pd.DataFrame,
    year: int,
) -> dict[str, Any]:
    """Compare available detail-head sum with the official total, retaining gaps."""
    column = f"cases_{year}"
    details = crime_data.loc[crime_data["record_type"].eq("Crime head"), column]
    numeric = pd.to_numeric(details, errors="coerce")
    all_india = state_data.loc[
        state_data["region_type"].eq(ALL_INDIA_REGION_TYPE), column
    ]
    if len(all_india) != 1:
        raise ValueError("NCRB state table must contain one All India total.")
    total = int(pd.to_numeric(all_india.iloc[0], errors="coerce"))
    missing_heads = int(numeric.isna().sum())
    available_sum = int(numeric.sum())
    return {
        "available_detail_sum": available_sum,
        "published_all_india_total": total,
        "missing_detail_rows": missing_heads,
        "reconciles": missing_heads == 0 and available_sum == total,
    }


def heatmap_state_data(
    state_data: pd.DataFrame,
    selected_states: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Return State/UT case values for the years present, excluding subtotal rows."""
    jurisdictions = state_data.loc[
        state_data["region_type"].isin(JURISDICTION_REGION_TYPES)
    ].copy()
    if selected_states:
        jurisdictions = jurisdictions.loc[
            jurisdictions["state_ut"].isin(selected_states)
        ]
    return jurisdictions.sort_values("state_ut").reset_index(drop=True)
