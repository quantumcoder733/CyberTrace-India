"""Source-aware filters and summaries for news-article metadata."""

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.dataset_catalog import load_csv_dataset
from src.eda._common import article_keys, category_frequency, multi_value_frequency
from src.eda.time_series import build_article_time_series


PROCESSED_NEWS_PATH = "data/processed/cybercrime_cleaned.csv"
GEOGRAPHY_SUPPORT_DATASETS = {
    "Countries": ("data/countries.csv", "country"),
    "Indian states": ("data/states_india.csv", "state"),
    "US states": ("data/states_us.csv", "state"),
    "Cities": ("data/cities.csv", "city"),
    "Continents": ("data/continents.csv", "continent"),
}
TAG_SUPPORT_DATASETS = {
    "Themes": ("data/themes.csv", "theme"),
    "Organisations": ("data/organisations.csv", "organisation"),
}
SEARCH_COLUMNS = (
    "country",
    "state",
    "city",
    "continent",
    "tone",
    "tone_label",
    "themes",
    "keywords",
    "organisations",
    "places",
    "matched_terms",
)
WEEKDAY_ORDER = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


@st.cache_data(show_spinner=False)
def load_processed_news_data() -> pd.DataFrame:
    """Load the existing cleaned article table without changing its source file."""
    data = load_csv_dataset(PROCESSED_NEWS_PATH)
    missing = {"article_id", "date"} - set(data.columns)
    if missing:
        raise ValueError(
            "The processed news dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )
    return data


@st.cache_data(show_spinner=False)
def load_geography_support_dataset(name: str) -> pd.DataFrame:
    """Load a whitelisted supporting geography table as a separate source."""
    if name not in GEOGRAPHY_SUPPORT_DATASETS:
        raise ValueError(f"Unknown supporting geography dataset: {name}")
    relative_path, _ = GEOGRAPHY_SUPPORT_DATASETS[name]
    return load_csv_dataset(relative_path)


@st.cache_data(show_spinner=False)
def load_tag_support_dataset(name: str) -> pd.DataFrame:
    """Load a whitelisted supporting theme or organisation aggregate table."""
    if name not in TAG_SUPPORT_DATASETS:
        raise ValueError(f"Unknown supporting tag dataset: {name}")
    relative_path, _ = TAG_SUPPORT_DATASETS[name]
    return load_csv_dataset(relative_path)


def _date_values(data: pd.DataFrame) -> pd.Series:
    column = "date_raw" if "date_raw" in data.columns else "date"
    if column not in data.columns:
        return pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns]")
    return pd.to_datetime(data[column], format="mixed", errors="coerce")


def _tag_set(value: Any) -> set[str]:
    if not isinstance(value, str):
        return set()
    return {
        tag.strip().casefold()
        for tag in value.split(";")
        if tag.strip()
    }


def filter_news_articles(
    data: pd.DataFrame,
    *,
    start_date: date | pd.Timestamp | None = None,
    end_date: date | pd.Timestamp | None = None,
    years: tuple[int, ...] | list[int] = (),
    themes: tuple[str, ...] | list[str] = (),
    countries: tuple[str, ...] | list[str] = (),
    tones: tuple[str, ...] | list[str] = (),
    search_text: str = "",
) -> pd.DataFrame:
    """Apply metadata filters to a copy; article identifiers and source rows are retained."""
    if data.empty:
        return data.copy()
    if start_date is not None and end_date is not None:
        if pd.Timestamp(start_date) > pd.Timestamp(end_date):
            raise ValueError("The news date filter start must not be after its end.")

    mask = pd.Series(True, index=data.index)
    dates = _date_values(data)
    if start_date is not None:
        if dates.isna().all():
            return data.iloc[0:0].copy()
        mask &= dates.ge(pd.Timestamp(start_date))
    if end_date is not None:
        if dates.isna().all():
            return data.iloc[0:0].copy()
        end = pd.Timestamp(end_date).normalize() + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        mask &= dates.le(end)
    if years:
        if dates.isna().all():
            return data.iloc[0:0].copy()
        mask &= dates.dt.year.isin(years)
    if themes:
        if "themes" not in data.columns:
            return data.iloc[0:0].copy()
        chosen_themes = {theme.casefold() for theme in themes}
        mask &= data["themes"].map(
            lambda value: bool(_tag_set(value) & chosen_themes)
        )
    if countries:
        if "country" not in data.columns:
            return data.iloc[0:0].copy()
        chosen_countries = {country.strip().casefold() for country in countries}
        mask &= data["country"].astype("string").str.strip().str.casefold().isin(
            chosen_countries
        )
    if tones:
        if "tone" not in data.columns:
            return data.iloc[0:0].copy()
        chosen_tones = {tone.strip().casefold() for tone in tones}
        mask &= data["tone"].astype("string").str.strip().str.casefold().isin(
            chosen_tones
        )
    query = search_text.strip()
    if query:
        searchable = [column for column in SEARCH_COLUMNS if column in data.columns]
        if not searchable:
            return data.iloc[0:0].copy()
        matches = data[searchable].astype("string").apply(
            lambda column: column.str.contains(
                query,
                case=False,
                regex=False,
                na=False,
            )
        )
        mask &= matches.any(axis=1)
    return data.loc[mask].copy()


def news_overview(data: pd.DataFrame) -> dict[str, Any]:
    """Summarize selected article metadata and its available date/geography labels."""
    dates = _date_values(data).dropna()
    return {
        "article_count": int(article_keys(data).nunique()),
        "date_min": dates.min() if not dates.empty else None,
        "date_max": dates.max() if not dates.empty else None,
        "unique_themes": int(multi_value_frequency(data, "themes").shape[0]),
        "unique_countries": int(category_frequency(data, "country").shape[0]),
        "tone_distribution": tone_distribution(data),
    }


def available_news_years(data: pd.DataFrame) -> list[int]:
    """Return observed publication years without relying on fabricated calendar rows."""
    dates = _date_values(data).dropna()
    return sorted(dates.dt.year.unique().astype(int).tolist())


def theme_frequency(data: pd.DataFrame) -> pd.DataFrame:
    """Count each semicolon-delimited theme once per unique article."""
    return multi_value_frequency(data, "themes")


def organisation_frequency(data: pd.DataFrame) -> pd.DataFrame:
    """Count each semicolon-delimited organisation once per unique article."""
    return multi_value_frequency(data, "organisations")


def tone_distribution(data: pd.DataFrame) -> pd.DataFrame:
    """Count observed source-supplied coarse tone categories by unique article."""
    return category_frequency(data, "tone")


def tone_label_distribution(data: pd.DataFrame) -> pd.DataFrame:
    """Count the source's more detailed tone-label field by unique article."""
    return category_frequency(data, "tone_label")


def geographic_frequency(data: pd.DataFrame, field: str) -> pd.DataFrame:
    """Count article metadata labels without inferring incident or victim locations."""
    if field not in {"country", "continent", "state", "city"}:
        raise ValueError(f"Unsupported article geography field: {field}")
    return category_frequency(data, field)


def article_time_series(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Reuse the EDA article time-series builder for yearly, monthly and seasonal tables."""
    result = build_article_time_series(data)
    empty_monthly = pd.DataFrame(
        columns=[
            "month",
            "unique_articles",
            "year",
            "month_num",
            "month_complete",
            "rolling_12_month_mean",
            "year_over_year_change_pct",
        ]
    )
    empty_yearly = pd.DataFrame(
        columns=[
            "year",
            "unique_articles",
            "months_observed",
            "complete_months",
            "complete_calendar_year",
            "year_over_year_change_pct",
        ]
    )
    empty_seasonality = pd.DataFrame(
        columns=["month", "mean_articles", "median_articles", "full_years"]
    )
    return {
        "monthly": result.get("monthly")
        if isinstance(result.get("monthly"), pd.DataFrame)
        else empty_monthly,
        "yearly": result.get("yearly")
        if isinstance(result.get("yearly"), pd.DataFrame)
        else empty_yearly,
        "seasonality": result.get("seasonality")
        if isinstance(result.get("seasonality"), pd.DataFrame)
        else empty_seasonality,
    }


def weekday_frequency(data: pd.DataFrame) -> pd.DataFrame:
    """Count unique dated article records by weekday derived from the publication date."""
    if data.empty:
        return pd.DataFrame(columns=["weekday", "article_count"])
    dates = _date_values(data)
    rows = pd.DataFrame(
        {
            "record_key": article_keys(data),
            "weekday": dates.dt.day_name(),
        },
        index=data.index,
    ).dropna(subset=["weekday"])
    counts = (
        rows.drop_duplicates(["record_key", "weekday"])
        .groupby("weekday", as_index=False)["record_key"]
        .nunique()
        .rename(columns={"record_key": "article_count"})
    )
    counts["weekday"] = pd.Categorical(
        counts["weekday"],
        categories=WEEKDAY_ORDER,
        ordered=True,
    )
    return counts.sort_values("weekday").reset_index(drop=True)


def tone_by_year(data: pd.DataFrame) -> pd.DataFrame:
    """Return source-supplied tone counts and within-year shares by article year."""
    if data.empty or "tone" not in data.columns:
        return pd.DataFrame(columns=["year", "tone", "article_count", "share_pct"])
    dates = _date_values(data)
    rows = pd.DataFrame(
        {
            "record_key": article_keys(data),
            "year": dates.dt.year,
            "tone": data["tone"].astype("string").str.strip().str.casefold(),
        },
        index=data.index,
    ).dropna(subset=["year", "tone"])
    rows = rows.loc[rows["tone"].ne("")]
    counts = (
        rows.drop_duplicates(["record_key", "year", "tone"])
        .groupby(["year", "tone"], as_index=False)["record_key"]
        .nunique()
        .rename(columns={"record_key": "article_count"})
        .sort_values(["year", "tone"])
    )
    totals = counts.groupby("year")["article_count"].transform("sum")
    counts["share_pct"] = counts["article_count"] / totals * 100
    return counts.reset_index(drop=True)


def theme_by_year(
    data: pd.DataFrame,
    selected_themes: tuple[str, ...] | list[str],
) -> pd.DataFrame:
    """Compare selected theme mentions over time within the selected article records."""
    columns = ["year", "value", "article_count"]
    if data.empty or not selected_themes:
        return pd.DataFrame(columns=columns)
    dates = _date_values(data)
    dated = data.loc[dates.notna()].copy()
    if dated.empty:
        return pd.DataFrame(columns=columns)
    dated["__news_year"] = dates.loc[dates.notna()].dt.year
    selected = {theme.casefold() for theme in selected_themes}
    yearly = []
    for year, group in dated.groupby("__news_year", sort=True):
        frequency = theme_frequency(group)
        frequency = frequency.loc[frequency["value"].isin(selected)].copy()
        if not frequency.empty:
            frequency.insert(0, "year", int(year))
            yearly.append(frequency)
    return (
        pd.concat(yearly, ignore_index=True)
        if yearly
        else pd.DataFrame(columns=columns)
    )
