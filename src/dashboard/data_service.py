"""Cached, source-preserving data access and overview calculations."""

from dataclasses import dataclass
import re
from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import load_dataset
from src.dashboard.config import I4C_DATA_PATH, NCRB_CRIME_HEAD_PATH, NCRB_STATE_PATH
from src.eda._common import article_keys
from src.eda.i4c_analysis import REQUIRED_COLUMNS as I4C_REQUIRED_COLUMNS
from src.eda.ncrb_analysis import validate_ncrb_tables
from src.eda.time_series import build_article_time_series


YEAR_COLUMN_PATTERN = re.compile(r"^cases_(\d{4})$")
JURISDICTION_REGION_TYPES = {"State", "Union Territory"}
ALL_INDIA_REGION_TYPE = "Official total - All India"


@dataclass(frozen=True)
class OverviewMetrics:
    """Source-specific figures shown on the overview page."""

    news_article_count: int
    news_date_min: pd.Timestamp | None
    news_date_max: pd.Timestamp | None
    news_invalid_date_count: int
    ncrb_latest_year: int | None
    ncrb_latest_cases: int | None
    ncrb_previous_year: int | None
    ncrb_previous_cases: int | None
    ncrb_yoy_change_pct: float | None
    ncrb_jurisdiction_count: int


@st.cache_data(show_spinner=False)
def load_news_data() -> pd.DataFrame:
    """Load the original news metadata using the project’s shared loader."""
    data = load_dataset()
    required = {"article_id", "date"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(
            "The primary news dataset is missing required columns: "
            + ", ".join(missing)
        )
    return data


@st.cache_data(show_spinner=False)
def load_ncrb_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and reconcile official jurisdiction and crime-head case tables."""
    if not NCRB_STATE_PATH.is_file() or not NCRB_CRIME_HEAD_PATH.is_file():
        raise FileNotFoundError(
            "Official NCRB data files are unavailable under data/official/."
        )
    state_data = pd.read_csv(NCRB_STATE_PATH)
    crime_data = pd.read_csv(NCRB_CRIME_HEAD_PATH)
    validate_ncrb_tables(state_data, crime_data)
    return state_data, crime_data


@st.cache_data(show_spinner=False)
def load_i4c_data() -> pd.DataFrame:
    """Load I4C aggregates while retaining their qualifiers and source periods."""
    if not I4C_DATA_PATH.is_file():
        raise FileNotFoundError("The I4C aggregate file is unavailable under data/official/.")
    data = pd.read_csv(I4C_DATA_PATH, dtype={"value": "string"})
    missing = sorted(I4C_REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(
            "The I4C aggregate file is missing required columns: "
            + ", ".join(missing)
        )
    return data


@st.cache_data(show_spinner=False)
def get_news_monthly_coverage(data: pd.DataFrame) -> pd.DataFrame:
    """Reuse the EDA time-series aggregation for unique article coverage counts."""
    analysis = build_article_time_series(data)
    monthly = analysis["monthly"]
    if not isinstance(monthly, pd.DataFrame):
        raise TypeError("The article time-series analyzer returned an invalid monthly table.")
    if monthly.empty:
        return pd.DataFrame(columns=["month", "unique_articles"])
    return monthly.copy()


def _case_year_columns(data: pd.DataFrame) -> list[tuple[int, str]]:
    columns = []
    for column in data.columns:
        match = YEAR_COLUMN_PATTERN.fullmatch(str(column))
        if match:
            columns.append((int(match.group(1)), str(column)))
    return sorted(columns)


def calculate_overview_metrics(
    news_data: pd.DataFrame,
    ncrb_state_data: pd.DataFrame,
) -> OverviewMetrics:
    """Calculate news and NCRB metrics from their own source rows."""
    if not {"article_id", "date"}.issubset(news_data.columns):
        raise ValueError("News overview requires article_id and date columns.")
    article_count = int(article_keys(news_data).nunique())
    parsed_dates = pd.to_datetime(news_data["date"], format="mixed", errors="coerce")
    valid_dates = parsed_dates.dropna()

    if not {"region_type", "state_ut"}.issubset(ncrb_state_data.columns):
        raise ValueError("NCRB state data requires region_type and state_ut columns.")
    year_columns = _case_year_columns(ncrb_state_data)
    total_rows = ncrb_state_data.loc[
        ncrb_state_data["region_type"].eq(ALL_INDIA_REGION_TYPE)
    ]
    if len(total_rows) != 1:
        raise ValueError("NCRB table must contain exactly one published All India total.")
    all_india = total_rows.iloc[0]
    available_years = [
        (year, column)
        for year, column in year_columns
        if pd.notna(pd.to_numeric(pd.Series([all_india[column]]), errors="coerce").iloc[0])
    ]
    latest_year: int | None = None
    latest_cases: int | None = None
    previous_year: int | None = None
    previous_cases: int | None = None
    yoy_change: float | None = None
    if available_years:
        latest_year, latest_column = available_years[-1]
        latest_value = pd.to_numeric(
            pd.Series([all_india[latest_column]]), errors="coerce"
        ).iloc[0]
        latest_cases = int(latest_value)
        if len(available_years) > 1:
            previous_year, previous_column = available_years[-2]
            previous_value = pd.to_numeric(
                pd.Series([all_india[previous_column]]), errors="coerce"
            ).iloc[0]
            previous_cases = int(previous_value)
            if previous_value != 0:
                yoy_change = float((latest_value - previous_value) / previous_value * 100)

    jurisdictions = ncrb_state_data.loc[
        ncrb_state_data["region_type"].isin(JURISDICTION_REGION_TYPES)
    ]
    return OverviewMetrics(
        news_article_count=article_count,
        news_date_min=valid_dates.min() if not valid_dates.empty else None,
        news_date_max=valid_dates.max() if not valid_dates.empty else None,
        news_invalid_date_count=int(parsed_dates.isna().sum()),
        ncrb_latest_year=latest_year,
        ncrb_latest_cases=latest_cases,
        ncrb_previous_year=previous_year,
        ncrb_previous_cases=previous_cases,
        ncrb_yoy_change_pct=yoy_change,
        ncrb_jurisdiction_count=int(jurisdictions["state_ut"].nunique()),
    )


def get_ncrb_all_india_trend(state_data: pd.DataFrame) -> pd.DataFrame:
    """Build the published All India registered-case trend without recomputing totals."""
    rows = state_data.loc[state_data["region_type"].eq(ALL_INDIA_REGION_TYPE)]
    if len(rows) != 1:
        raise ValueError("NCRB table must contain exactly one published All India total.")
    source_row = rows.iloc[0]
    trend = pd.DataFrame(
        [
            {
                "year": year,
                "registered_cases": pd.to_numeric(
                    pd.Series([source_row[column]]), errors="coerce"
                ).iloc[0],
            }
            for year, column in _case_year_columns(state_data)
        ]
    ).dropna(subset=["registered_cases"])
    if trend.empty:
        return trend.assign(year_over_year_change_pct=pd.Series(dtype="float64"))
    trend["registered_cases"] = trend["registered_cases"].astype("int64")
    trend["year_over_year_change_pct"] = (
        trend["registered_cases"].pct_change(fill_method=None) * 100
    )
    return trend


def get_ncrb_jurisdiction_comparison(
    state_data: pd.DataFrame,
    year: int,
    *,
    limit: int = 10,
) -> pd.DataFrame:
    """Return State/UT jurisdiction rows for one reported year, excluding subtotals."""
    column = f"cases_{year}"
    if column not in state_data.columns:
        return pd.DataFrame()
    jurisdictions = state_data.loc[
        state_data["region_type"].isin(JURISDICTION_REGION_TYPES)
    ].copy()
    jurisdictions["registered_cases"] = pd.to_numeric(
        jurisdictions[column], errors="coerce"
    )
    return jurisdictions.dropna(subset=["registered_cases"]).nlargest(
        limit,
        "registered_cases",
    )


def get_ncrb_crime_head_comparison(
    crime_data: pd.DataFrame,
    year: int,
    *,
    limit: int = 10,
) -> pd.DataFrame:
    """Return detail crime heads only; section and All India totals are excluded."""
    column = f"cases_{year}"
    if column not in crime_data.columns:
        return pd.DataFrame()
    details = crime_data.loc[crime_data["record_type"].eq("Crime head")].copy()
    details["registered_cases"] = pd.to_numeric(details[column], errors="coerce")
    return details.dropna(subset=["registered_cases"]).nlargest(
        limit,
        "registered_cases",
    )


def get_i4c_measure(data: pd.DataFrame, measure: str) -> pd.Series | None:
    """Retrieve one qualified I4C statement without annualizing or merging it."""
    rows = data.loc[data["measure"].eq(measure)]
    if rows.empty:
        return None
    if len(rows) > 1:
        raise ValueError(f"I4C measure '{measure}' has multiple source statements.")
    return rows.iloc[0]


def source_dimensions(data: pd.DataFrame) -> dict[str, Any]:
    """Return a compact shape summary for the dashboard's independent source tables."""
    return {"rows": int(data.shape[0]), "columns": int(data.shape[1])}
