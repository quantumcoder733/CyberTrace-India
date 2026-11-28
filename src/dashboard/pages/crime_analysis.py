"""Interactive descriptive analysis of official NCRB registered cybercrime cases."""

from html import escape
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.components import (
    metric_card,
    page_header,
    section_heading,
    source_note,
    style_plotly_figure,
)
from src.dashboard.config import COLORS
from src.dashboard.crime_service import (
    available_crime_heads,
    available_crime_years,
    crime_head_distribution,
    crime_head_trends,
    detail_total_completeness,
    heatmap_state_data,
    national_case_series,
    national_year_metrics,
    state_case_change,
    state_case_ranking,
)
from src.dashboard.data_service import load_ncrb_data


NCRB_RELEASE_URL = (
    "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2287039&lang=1&reg=48"
)


def _header() -> None:
    page_header(
        "OFFICIAL ADMINISTRATIVE DATA · NCRB",
        "Crime Analysis",
        "Explore cybercrime cases registered under the NCRB source scope by year, "
        "State/UT, and reported crime head. These are official reported cases—not the "
        "complete prevalence of cybercrime, complaints, or financial transactions.",
    )


def _metric_row(metrics: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(metrics), gap="medium")
    for column, (label, value, context) in zip(columns, metrics):
        with column:
            metric_card(label, value, context)


def _format_count(value: Any) -> str:
    return "Unavailable" if value is None or pd.isna(value) else f"{int(value):,}"


def _national_trend_chart(trend: pd.DataFrame, selected_year: int) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=trend["year"],
            y=trend["registered_cases"],
            mode="lines+markers",
            name="All India registered cases",
            line={"color": COLORS["blue"], "width": 3},
            marker={
                "color": [
                    COLORS["cyan"] if int(year) == selected_year else COLORS["blue"]
                    for year in trend["year"]
                ],
                "size": [
                    12 if int(year) == selected_year else 7
                    for year in trend["year"]
                ],
            },
            customdata=trend[["year_over_year_change_pct"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>Registered cases: %{y:,.0f}<br>"
                "Year-over-year change: %{customdata[0]:.1f}%<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(title_text="Report year", dtick=1)
    figure.update_yaxes(title_text="NCRB registered cases", rangemode="tozero")
    return style_plotly_figure(
        figure,
        title="All India registered-case trend",
    )


def _national_change_chart(trend: pd.DataFrame) -> go.Figure:
    changes = trend.assign(
        change_cases=trend["registered_cases"].diff(),
        change_year=trend["year"],
    ).dropna(subset=["change_cases"])
    figure = go.Figure(
        go.Bar(
            x=changes["change_year"],
            y=changes["change_cases"],
            marker={
                "color": [
                    COLORS["cyan"] if value >= 0 else COLORS["amber"]
                    for value in changes["change_cases"]
                ]
            },
            hovertemplate=(
                "<b>%{x}</b><br>Change from prior reported year: "
                "%{y:+,.0f} cases<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.update_xaxes(title_text="Later report year", dtick=1)
    figure.update_yaxes(title_text="Change in registered cases")
    return style_plotly_figure(figure, title="Absolute year-over-year change")


def _state_ranking_chart(ranking: pd.DataFrame, year: int) -> go.Figure:
    ordered = ranking.sort_values("registered_cases", ascending=True)
    figure = go.Figure(
        go.Bar(
            x=ordered["registered_cases"],
            y=ordered["state_ut"],
            orientation="h",
            marker={
                "color": ordered["registered_cases"],
                "colorscale": [[0, "#1c537c"], [1, COLORS["cyan"]]],
                "line": {"width": 0},
            },
            customdata=ordered[["region_type"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>Registered cases: %{x:,.0f}<br>"
                "Jurisdiction: %{customdata[0]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.update_xaxes(title_text=f"Registered cases ({year})", rangemode="tozero")
    figure.update_yaxes(title_text=None)
    figure.update_layout(height=max(480, min(940, 24 * len(ordered) + 100)))
    return style_plotly_figure(
        figure,
        title=f"State/UT comparison · {year}",
    )


def _crime_treemap(distribution: pd.DataFrame, year: int) -> go.Figure:
    available = distribution.dropna(subset=["registered_cases"]).copy()
    figure = go.Figure(
        go.Treemap(
            labels=available["crime_head"],
            parents=[""] * len(available),
            values=available["registered_cases"],
            marker={
                "colors": available["registered_cases"],
                "colorscale": [[0, "#1c537c"], [1, COLORS["cyan"]]],
                "line": {"color": COLORS["surface"], "width": 2},
            },
            customdata=available[["registered_cases"]].to_numpy(),
            hovertemplate=(
                "<b>%{label}</b><br>Registered cases: %{customdata[0]:,.0f}"
                "<extra></extra>"
            ),
            tiling={"packing": "squarify"},
        )
    )
    figure.update_layout(height=520)
    return style_plotly_figure(
        figure,
        title=f"Detail crime-head distribution · {year}",
    )


def _crime_head_trend_chart(trends: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for crime_head, group in trends.groupby("crime_head", sort=True):
        figure.add_trace(
            go.Scatter(
                x=group["year"],
                y=group["registered_cases"],
                mode="lines+markers",
                name=str(crime_head),
                connectgaps=False,
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>%{x}: %{y:,.0f} cases"
                    "<extra></extra>"
                ),
            )
        )
    figure.update_xaxes(title_text="Report year", dtick=1)
    figure.update_yaxes(title_text="Registered cases", rangemode="tozero")
    return style_plotly_figure(figure, title="Selected crime heads across years")


def _state_year_heatmap(state_data: pd.DataFrame) -> go.Figure:
    years = [
        int(str(column).removeprefix("cases_"))
        for column in state_data.columns
        if str(column).startswith("cases_")
    ]
    ordered = state_data.sort_values("state_ut")
    values = ordered[[f"cases_{year}" for year in years]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    figure = go.Figure(
        go.Heatmap(
            x=years,
            y=ordered["state_ut"],
            z=values.to_numpy(),
            colorscale=[[0, "#0d1726"], [0.55, "#1c537c"], [1, COLORS["cyan"]]],
            colorbar={"title": "Registered cases"},
            hovertemplate=(
                "<b>%{y}</b><br>Report year: %{x}<br>"
                "Registered cases: %{z:,.0f}<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    figure.update_xaxes(title_text="Report year", dtick=1)
    figure.update_yaxes(title_text="State / Union Territory")
    figure.update_layout(height=max(460, min(900, 20 * len(ordered) + 100)))
    return style_plotly_figure(figure, title="State/UT registered-case heatmap")


def _render_insights(
    trend: pd.DataFrame,
    change: pd.DataFrame,
    selected_states: list[str],
    start_year: int,
    end_year: int,
) -> None:
    section_heading(
        "DESCRIPTIVE INSIGHTS",
        "What the selected counts show",
        "These observations describe the published counts only; they do not establish cause or risk.",
    )
    national_changes = trend.assign(
        change_cases=trend["registered_cases"].diff()
    ).dropna(subset=["change_cases"])
    if not national_changes.empty:
        largest_increase = national_changes.loc[
            national_changes["change_cases"].idxmax()
        ]
        national_note = (
            f"Largest absolute year-over-year increase in this series: "
            f"{int(largest_increase['change_cases']):,} cases from "
            f"{int(largest_increase['year']) - 1} to {int(largest_increase['year'])}."
        )
        st.info(national_note)
    else:
        st.info("A year-over-year increase cannot be calculated from fewer than two years.")

    positive_base = change.dropna(subset=["change_pct"])
    if positive_base.empty:
        st.info(
            f"No selected jurisdiction has a positive {start_year} baseline for a "
            "percentage-growth comparison."
        )
        return
    fastest = positive_base.iloc[0]
    largest_absolute = change.sort_values("change_cases", ascending=False).iloc[0]
    state_scope = (
        f"within {len(selected_states)} selected jurisdictions"
        if selected_states
        else "across all available State/UT jurisdictions"
    )
    st.markdown(
        f"- **Fastest percentage growth:** {fastest['state_ut']} changed from "
        f"{int(fastest['start_year_cases']):,} to {int(fastest['end_year_cases']):,} "
        f"registered cases ({fastest['change_pct']:+.1f}%) between "
        f"{start_year} and {end_year} {state_scope}. Zero baselines are excluded."
    )
    st.markdown(
        f"- **Largest absolute increase:** {largest_absolute['state_ut']} recorded "
        f"{int(largest_absolute['change_cases']):+,} additional registered cases "
        f"between {start_year} and {end_year}."
    )


def render_crime_analysis() -> None:
    """Render the official NCRB national, State/UT, and crime-head analysis."""
    _header()
    try:
        state_data, crime_data = load_ncrb_data()
    except (FileNotFoundError, OSError, RuntimeError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Validated NCRB data could not be loaded: {escape(str(error))}")
        return
    years = available_crime_years(state_data)
    if not years:
        st.info("The NCRB source does not contain report-year columns to analyze.")
        return
    trend = national_case_series(state_data)
    categories = available_crime_heads(crime_data)
    if trend.empty or not categories:
        st.info("The validated NCRB tables do not contain usable national or category rows.")
        return

    year_col, range_col = st.columns((0.55, 1.45), gap="medium")
    with year_col:
        selected_year = st.selectbox(
            "Report year",
            options=years,
            index=len(years) - 1,
            key="crime_analysis_year",
        )
    with range_col:
        year_range = st.select_slider(
            "State/UT change comparison period",
            options=years,
            value=(years[0], years[-1]) if len(years) > 1 else years[0],
            key="crime_analysis_change_range",
        )
    if isinstance(year_range, tuple):
        start_year, end_year = int(year_range[0]), int(year_range[1])
    else:
        start_year = end_year = int(year_range)

    available_states = sorted(
        state_data.loc[
            state_data["region_type"].isin(["State", "Union Territory"]),
            "state_ut",
        ].astype(str).unique()
    )
    selected_states = st.multiselect(
        "State/UT comparison filter",
        options=available_states,
        default=[],
        help="Leave empty to include all 36 State/UT jurisdictions.",
        key="crime_analysis_states",
    )

    base_distribution = crime_head_distribution(crime_data, selected_year)
    default_heads = (
        base_distribution.dropna(subset=["registered_cases"])
        .head(6)["crime_head"]
        .astype(str)
        .tolist()
    )
    selected_heads = st.multiselect(
        "Crime-head filter",
        options=categories,
        default=default_heads,
        help="Defaults to the six largest available detail heads in the selected year.",
        key="crime_analysis_heads",
    )

    try:
        metrics = national_year_metrics(state_data, crime_data, selected_year)
        ranking = state_case_ranking(state_data, selected_year, selected_states)
        distribution = crime_head_distribution(crime_data, selected_year, selected_heads)
        completeness = detail_total_completeness(state_data, crime_data, selected_year)
    except (TypeError, ValueError, KeyError) as error:
        st.error(f"Could not calculate the selected NCRB view: {escape(str(error))}")
        return
    if ranking.empty:
        st.info("No State/UT rows match the current jurisdiction filter.")
    if selected_heads and distribution.empty:
        st.info("No crime-head values are available for this year and selection.")

    national_change = metrics["year_over_year_change_pct"]
    change_label = (
        f"{national_change:+.1f}%"
        if national_change is not None
        else "Unavailable"
    )
    highest = ranking.iloc[0] if not ranking.empty else None
    lowest = ranking.iloc[-1] if not ranking.empty else None
    _metric_row(
        [
            (
                f"All India registered cases · {selected_year}",
                _format_count(metrics["registered_cases"]),
                "Published NCRB total; registered cases only",
            ),
            (
                "Year-over-year change",
                change_label,
                "Compared with the prior available report year",
            ),
            (
                "Highest selected State/UT",
                (
                    f"{highest['state_ut']} · {int(highest['registered_cases']):,}"
                    if highest is not None
                    else "Unavailable"
                ),
                "Within selected jurisdiction filter",
            ),
            (
                "Lowest selected State/UT",
                (
                    f"{lowest['state_ut']} · {int(lowest['registered_cases']):,}"
                    if lowest is not None
                    else "Unavailable"
                ),
                "Within selected jurisdiction filter",
            ),
        ]
    )

    section_heading(
        "NATIONAL TREND",
        "Registered cases over time",
        "The All India series uses the published total row. Five annual values support description, not robust forecasting.",
    )
    trend_col, change_col = st.columns((1.1, 0.9), gap="large")
    with trend_col:
        st.plotly_chart(
            _national_trend_chart(trend, selected_year),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
    with change_col:
        st.plotly_chart(
            _national_change_chart(trend),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )

    section_heading(
        "JURISDICTION ANALYSIS",
        f"State/UT counts · {selected_year}",
        "Counts are not population-adjusted risk rankings. Only rows typed State or Union Territory are included.",
    )
    if not ranking.empty:
        left, right = st.columns((1.1, 0.9), gap="large")
        with left:
            st.plotly_chart(
                _state_ranking_chart(ranking, selected_year),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
        with right:
            ranking_table = ranking[
                ["state_ut", "region_type", "registered_cases"]
            ].copy()
            ranking_table.insert(0, "rank", range(1, len(ranking_table) + 1))
            st.dataframe(
                ranking_table,
                width="stretch",
                height=560,
                hide_index=True,
            )
            st.plotly_chart(
                _state_year_heatmap(
                    heatmap_state_data(state_data, selected_states)
                ),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
    state_changes = state_case_change(
        state_data,
        start_year,
        end_year,
        selected_states,
    )
    _render_insights(
        trend,
        state_changes,
        selected_states,
        start_year,
        end_year,
    )
    if not state_changes.empty:
        with st.expander(f"State/UT change table · {start_year}–{end_year}"):
            st.dataframe(state_changes, width="stretch", hide_index=True)

    section_heading(
        "CRIME-HEAD COMPOSITION",
        f"Detail categories · {selected_year}",
        "The category filter applies only to crime-head views; the NCRB source does not cross-tabulate crime head by State/UT.",
    )
    if completeness["reconciles"]:
        st.caption(
            f"All {len(categories)} available detail-head rows reconcile to the published "
            f"{selected_year} total of {completeness['published_all_india_total']:,} cases."
        )
    else:
        st.warning(
            f"{completeness['missing_detail_rows']} detail-head source values are unavailable "
            f"for {selected_year}; the available detail sum "
            f"({completeness['available_detail_sum']:,}) is not treated as the All India total "
            f"({completeness['published_all_india_total']:,}). Missing dashes are not zero."
        )
    if selected_heads:
        category_col, category_trend_col = st.columns((0.9, 1.1), gap="large")
        with category_col:
            selected_distribution = distribution.dropna(subset=["registered_cases"])
            if selected_distribution.empty:
                st.info("No observed crime-head values match the current selection.")
            else:
                st.plotly_chart(
                    _crime_treemap(selected_distribution, selected_year),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
                st.dataframe(
                    selected_distribution[
                        ["crime_head", "registered_cases"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
        with category_trend_col:
            trends = crime_head_trends(crime_data, selected_heads)
            if trends.empty:
                st.info("No year-wise values are available for the selected crime heads.")
            else:
                st.plotly_chart(
                    _crime_head_trend_chart(trends),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
                missing_years = len(selected_heads) * len(years) - len(trends)
                if missing_years:
                    st.caption(
                        f"{missing_years:,} selected crime-head/year values are unavailable "
                        "in the source and are omitted, not imputed as zero."
                    )
        if not selected_distribution.empty:
            largest = selected_distribution.iloc[0]
            st.info(
                f"Largest selected detail category in {selected_year}: "
                f"{largest['crime_head']} ({int(largest['registered_cases']):,} "
                "registered cases)."
            )
    else:
        st.info("Select one or more crime heads to view category distributions and trends.")

    source_note(
        "Source: NCRB *Crime in India* 2024 tables, as reproduced in the Ministry of Home "
        "Affairs / Press Information Bureau release. Registered cases are administrative "
        "reported counts; reporting practices can differ by jurisdiction. No case-rate "
        "calculation or causal interpretation is made here.",
        NCRB_RELEASE_URL,
    )
