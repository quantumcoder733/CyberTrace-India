"""Time-series descriptions for article records and official NCRB counts."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.eda._common import article_keys, safe_stem, write_table
from src.eda.visualization import (
    plot_group_lines,
    plot_month_of_year,
    plot_frequency,
    plot_time_series,
)


def build_article_time_series(data: pd.DataFrame) -> dict[str, pd.DataFrame | int | str]:
    """Aggregate unique article records by month/year without incident claims."""
    if "date" not in data:
        return {
            "monthly": pd.DataFrame(),
            "yearly": pd.DataFrame(),
            "seasonality": pd.DataFrame(),
            "invalid_dates": int(len(data)),
            "note": "No date column is available.",
        }
    source_dates = data["date_raw"] if "date_raw" in data else data["date"]
    dates = pd.to_datetime(source_dates, format="mixed", errors="coerce")
    valid = dates.notna()
    rows = pd.DataFrame(
        {"date": dates.loc[valid], "record_key": article_keys(data).loc[valid]}
    ).drop_duplicates(["date", "record_key"])
    if rows.empty:
        return {
            "monthly": pd.DataFrame(),
            "yearly": pd.DataFrame(),
            "seasonality": pd.DataFrame(),
            "invalid_dates": int((~valid).sum()),
            "note": "No valid dates are available for aggregation.",
        }

    rows["month"] = rows["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        rows.groupby("month")["record_key"]
        .nunique()
        .rename("unique_articles")
        .to_frame()
    )
    complete_months = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
    monthly = monthly.reindex(complete_months, fill_value=0).rename_axis("month").reset_index()
    monthly["year"] = monthly["month"].dt.year
    monthly["month_num"] = monthly["month"].dt.month
    month_end = monthly["month"] + pd.offsets.MonthEnd(0)
    first_date = dates.loc[valid].min()
    last_date = dates.loc[valid].max()
    monthly["month_complete"] = (
        (
            monthly["month"].gt(first_date.to_period("M").to_timestamp())
            | (first_date.day == 1)
        )
        & month_end.le(last_date)
    )
    rolling_mean = monthly["unique_articles"].rolling(window=12, min_periods=12).mean()
    complete_rolling_window = (
        monthly["month_complete"].rolling(window=12, min_periods=12).sum().eq(12)
    )
    monthly["rolling_12_month_mean"] = rolling_mean.where(complete_rolling_window)
    previous_year = monthly["unique_articles"].shift(12)
    monthly["year_over_year_change_pct"] = (
        (monthly["unique_articles"] - previous_year) / previous_year.where(previous_year.ne(0)) * 100
    )
    monthly["year_over_year_change_pct"] = monthly[
        "year_over_year_change_pct"
    ].where(monthly["month_complete"] & monthly["month_complete"].shift(12, fill_value=False))

    yearly = (
        monthly.groupby("year", as_index=False)
        .agg(
            unique_articles=("unique_articles", "sum"),
            months_observed=("month_num", "nunique"),
            complete_months=("month_complete", "sum"),
        )
    )
    yearly["complete_calendar_year"] = yearly["complete_months"].eq(12)
    yearly_change = yearly["unique_articles"].pct_change(fill_method=None) * 100
    adjacent_complete_years = (
        yearly["complete_calendar_year"]
        & yearly["complete_calendar_year"].shift(1, fill_value=False)
        & yearly["year"].diff().eq(1)
    )
    yearly["year_over_year_change_pct"] = yearly_change.where(adjacent_complete_years)

    full_years = yearly.loc[yearly["complete_calendar_year"], "year"]
    seasonality = (
        monthly.loc[monthly["year"].isin(full_years)]
        .groupby("month_num", as_index=False)
        .agg(
            mean_articles=("unique_articles", "mean"),
            median_articles=("unique_articles", "median"),
            full_years=("year", "nunique"),
        )
        .rename(columns={"month_num": "month"})
    )
    note = (
        "Counts are unique article records in this sample. The 12-month rolling mean and "
        "seasonal summary describe media-sample coverage, not cybercrime incidence."
    )
    return {
        "monthly": monthly,
        "yearly": yearly,
        "seasonality": seasonality,
        "invalid_dates": int((~valid).sum()),
        "complete_months": int(monthly["month_complete"].sum()),
        "incomplete_months": int((~monthly["month_complete"]).sum()),
        "note": note,
    }


def analyze_article_time_series(
    data: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
    dataset_name: str = "news article sample",
) -> dict[str, Any]:
    result = build_article_time_series(data)
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    prefix = safe_stem(dataset_name)

    for key in ("monthly", "yearly", "seasonality"):
        table = result[key]
        if isinstance(table, pd.DataFrame) and not table.empty:
            write_table(table, table_root / f"{prefix}_{key}_trend.csv")
    monthly = result["monthly"]
    yearly = result["yearly"]
    seasonality = result["seasonality"]
    if isinstance(monthly, pd.DataFrame) and not monthly.empty:
        plot_time_series(
            monthly,
            "month",
            "unique_articles",
            figure_root / f"{prefix}_monthly_unique_articles.png",
            "News-sample article volume by month (not incident incidence)",
            rolling=monthly["rolling_12_month_mean"],
        )
    if isinstance(yearly, pd.DataFrame) and not yearly.empty:
        plot_time_series(
            yearly,
            "year",
            "unique_articles",
            figure_root / f"{prefix}_yearly_unique_articles.png",
            "News-sample article volume by year (partial years labeled in table)",
            rolling=None,
        )
    if isinstance(seasonality, pd.DataFrame) and not seasonality.empty:
        plot_month_of_year(
            seasonality,
            figure_root / f"{prefix}_seasonality_complete_years.png",
            "News-sample monthly seasonality (complete observed years only)",
        )
    return result


def analyze_supporting_time_series(
    data: pd.DataFrame,
    dataset_name: str,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, Any]:
    """Analyze a single supporting time table without merging it with other sources."""
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    prefix = safe_stem(dataset_name)

    if "month" in data.columns:
        source_month = data["month"].astype("string").str.strip()
        parsed = pd.to_datetime(source_month, format="%Y-%m", errors="coerce")
        if parsed.notna().sum() != len(data) or parsed.duplicated().any():
            return {
                "analyzed": False,
                "note": "Month values are invalid or duplicated; no resampling was applied.",
            }
        table = data.copy(deep=True)
        table["month_start"] = parsed
        table = table.sort_values("month_start")
        write_table(table, table_root / f"{prefix}_monthly_source_series.csv")
        value_columns = [
            str(column)
            for column in data.select_dtypes(include=["number"]).columns
        ]
        for column in value_columns:
            plot_time_series(
                table,
                "month_start",
                column,
                figure_root / f"{prefix}_{safe_stem(column)}_monthly.png",
                f"{dataset_name}: {column} as published (separate aggregate series)",
            )
        return {
            "analyzed": True,
            "table": table,
            "value_columns": value_columns,
            "note": "Month-level source series; not reconciled or joined to the article sample.",
        }

    if {"year", "tone", "articles"}.issubset(data.columns):
        long = data[["year", "tone", "articles"]].copy()
        long["year"] = pd.to_numeric(long["year"], errors="coerce")
        long["articles"] = pd.to_numeric(long["articles"], errors="coerce")
        long = long.dropna(subset=["year", "tone", "articles"])
        if long.duplicated(["year", "tone"]).any():
            return {
                "analyzed": False,
                "note": "Year/tone combinations are duplicated; no automatic aggregation was applied.",
            }
        write_table(long, table_root / f"{prefix}_year_tone_source_series.csv")
        plot_group_lines(
            long,
            "year",
            "articles",
            "tone",
            sorted(long["tone"].astype(str).unique()),
            figure_root / f"{prefix}_tone_by_year.png",
            f"{dataset_name}: source article counts by tone and year",
        )
        return {
            "analyzed": True,
            "table": long,
            "note": "Source tone counts are shown as supplied; no comparison to the sample was made.",
        }

    if "year" in data.columns:
        table = data.copy(deep=True)
        table["year"] = pd.to_numeric(table["year"], errors="coerce")
        table = table.dropna(subset=["year"]).sort_values("year")
        value_columns = [
            str(column)
            for column in table.select_dtypes(include=["number"]).columns
            if column != "year"
        ]
        aggregate_metrics = {
            "articles",
            "all_news_articles",
            "per_10k_news",
            "papers",
            "all_papers",
            "per_10k_papers",
            "patent_families",
            "all_patent_families",
        }
        value_columns = [column for column in value_columns if column in aggregate_metrics]
        if not value_columns:
            return {
                "analyzed": False,
                "note": (
                    "A year field is present, but no documented annual aggregate metric was "
                    "identified; record-level values are not plotted as a time series."
                ),
            }
        for column in value_columns:
            plot_time_series(
                table,
                "year",
                column,
                figure_root / f"{prefix}_{safe_stem(column)}_yearly.png",
                f"{dataset_name}: {column} as published",
            )
        if value_columns:
            write_table(table, table_root / f"{prefix}_yearly_source_series.csv")
        return {
            "analyzed": bool(value_columns),
            "table": table,
            "value_columns": value_columns,
            "note": "Year-indexed source series are analyzed independently.",
        }

    year_columns = [
        str(column)
        for column in data.columns
        if str(column).isdigit() or str(column).lower() == "2026_jan_jul"
    ]
    entity_columns = [str(column) for column in data.columns if str(column) not in year_columns]
    if year_columns and entity_columns:
        entity_column = entity_columns[0]
        long = data[[entity_column, *year_columns]].melt(
            id_vars=[entity_column], var_name="period", value_name="source_value"
        )
        long["source_value"] = pd.to_numeric(long["source_value"], errors="coerce")
        periods = sorted(
            long["period"].unique(),
            key=lambda value: int(str(value).split("_")[0]),
        )
        latest_period = periods[-1]
        top_entities = (
            long.loc[long["period"].eq(latest_period)]
            .nlargest(5, "source_value")[entity_column]
            .tolist()
        )
        long["period"] = pd.Categorical(long["period"], categories=periods, ordered=True)
        long = long.sort_values([entity_column, "period"])
        write_table(long, table_root / f"{prefix}_period_entity_source_values.csv")
        plot_group_lines(
            long,
            "period",
            "source_value",
            entity_column,
            top_entities,
            figure_root / f"{prefix}_top_entity_trends.png",
            f"{dataset_name}: source values by {entity_column} (units not inferred)",
        )
        return {
            "analyzed": True,
            "table": long,
            "top_entities_by_latest_value": top_entities,
            "note": (
                "Wide period values are visualized as supplied. The unit/denominator is not "
                "inferred; 2026 Jan–Jul remains a partial-year period."
            ),
        }

    return {
        "analyzed": False,
        "note": "No documented aggregate time series was identified; no trend was inferred.",
    }


def analyze_ncrb_time_series(
    state_data: pd.DataFrame,
    crime_data: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, Any]:
    """Reshape and summarize the five-year NCRB case-count tables independently."""
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    case_columns = [
        column for column in state_data.columns if str(column).startswith("cases_")
    ]
    year_names = [str(column).removeprefix("cases_") for column in case_columns]
    jurisdictions = state_data.loc[
        state_data["region_type"].isin(["State", "Union Territory"])
    ].copy()
    state_long = jurisdictions.melt(
        id_vars=["state_ut", "region_type"],
        value_vars=case_columns,
        var_name="year",
        value_name="registered_cases",
    )
    state_long["year"] = state_long["year"].str.replace("cases_", "", regex=False).astype(int)
    state_long["registered_cases"] = pd.to_numeric(
        state_long["registered_cases"], errors="coerce"
    )
    state_long["rank_within_year"] = state_long.groupby("year")["registered_cases"].rank(
        method="min", ascending=False
    )
    rank_2024 = (
        state_long.loc[state_long["year"].eq(2024)]
        .sort_values(["rank_within_year", "state_ut"])
        .reset_index(drop=True)
    )
    change_rows = (
        state_long.pivot(index=["state_ut", "region_type"], columns="year", values="registered_cases")
        .reset_index()
    )
    if 2020 in change_rows.columns and 2024 in change_rows.columns:
        change_rows["change_cases_2020_2024"] = change_rows[2024] - change_rows[2020]
        change_rows["change_pct_2020_2024"] = (
            change_rows["change_cases_2020_2024"] / change_rows[2020].where(change_rows[2020].ne(0)) * 100
        )

    all_india = state_data.loc[
        state_data["region_type"].eq("Official total - All India"),
        case_columns,
    ].iloc[0]
    india_trend = pd.DataFrame(
        {
            "year": [int(year) for year in year_names],
            "registered_cases": [int(all_india[column]) for column in case_columns],
        }
    )
    india_trend["year_over_year_change_pct"] = (
        india_trend["registered_cases"].pct_change() * 100
    )

    crime_rows = crime_data.loc[crime_data["record_type"].eq("Crime head")].copy()
    crime_columns = [column for column in crime_data if str(column).startswith("cases_")]
    crime_long = crime_rows.melt(
        id_vars=["crime_head"],
        value_vars=crime_columns,
        var_name="year",
        value_name="registered_cases",
    )
    crime_long["year"] = crime_long["year"].str.replace("cases_", "", regex=False).astype(int)
    crime_long["registered_cases"] = pd.to_numeric(
        crime_long["registered_cases"], errors="coerce"
    )
    top_2024 = (
        crime_long.loc[crime_long["year"].eq(2024)]
        .dropna(subset=["registered_cases"])
        .sort_values(["registered_cases", "crime_head"], ascending=[False, True])
        .reset_index(drop=True)
    )
    composition = top_2024.copy()
    all_india_row = crime_data.loc[
        crime_data["record_type"].eq("Official total - All India"), "cases_2024"
    ]
    if len(all_india_row) and composition["registered_cases"].sum() == float(all_india_row.iloc[0]):
        composition["share_of_2024_all_india_pct"] = (
            composition["registered_cases"] / float(all_india_row.iloc[0]) * 100
        )
    else:
        composition["share_of_2024_all_india_pct"] = np.nan
        composition["composition_note"] = (
            "Not calculated: detailed 2024 crime-head values do not reconcile to the published total."
        )

    outputs = {
        "state_long": state_long,
        "state_rank_2024": rank_2024,
        "state_change_2020_2024": change_rows,
        "all_india_trend": india_trend,
        "crime_head_long": crime_long,
        "crime_head_composition_2024": composition,
    }
    for name, table in outputs.items():
        write_table(table, table_root / f"ncrb_{name}.csv")

    plot_time_series(
        india_trend,
        "year",
        "registered_cases",
        figure_root / "ncrb_all_india_registered_cases.png",
        "NCRB registered cybercrime cases: five-year series",
    )
    plot_group_lines(
        state_long,
        "year",
        "registered_cases",
        "state_ut",
        rank_2024.head(10)["state_ut"].tolist(),
        figure_root / "ncrb_top_jurisdictions_trend.png",
        "NCRB registered cases: 10 highest 2024 jurisdiction counts",
    )
    plot_frequency(
        top_2024.rename(
            columns={"crime_head": "crime_head_label", "registered_cases": "case_count"}
        ),
        "crime_head_label",
        "case_count",
        figure_root / "ncrb_top_crime_heads_2024.png",
        "NCRB crime heads: highest registered-case counts in 2024",
        limit=15,
        count_label="Registered cases",
    )
    return {
        **outputs,
        "state_count": int(len(jurisdictions)),
        "years": [int(year) for year in year_names],
        "all_india_total_2024": int(india_trend.loc[india_trend["year"].eq(2024), "registered_cases"].iloc[0]),
        "top_crime_head_2024": top_2024.iloc[0]["crime_head"] if not top_2024.empty else None,
        "missing_crime_head_year_cells": int(crime_long["registered_cases"].isna().sum()),
        "observation_limit_note": (
            "NCRB series contains five annual observations (2020–2024); trends are descriptive "
            "and do not support long-horizon forecasting."
        ),
    }
