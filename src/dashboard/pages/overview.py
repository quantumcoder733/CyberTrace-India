"""Executive overview using separately labeled source datasets."""

from html import escape
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.components import (
    format_count,
    metric_card,
    page_header,
    section_heading,
    source_card,
    source_note,
    style_plotly_figure,
)
from src.dashboard.config import (
    APP_SUBTITLE,
    COLORS,
    I4C_MEASURE_LABELS,
    OFFICIAL_SOURCE_METADATA_PATH,
)
from src.dashboard.data_service import (
    OverviewMetrics,
    calculate_overview_metrics,
    get_i4c_measure,
    get_news_monthly_coverage,
    get_ncrb_all_india_trend,
    get_ncrb_crime_head_comparison,
    get_ncrb_jurisdiction_comparison,
    load_i4c_data,
    load_news_data,
    load_ncrb_data,
    source_dimensions,
)
from src.dashboard.financial_service import I4C_MEASURE_ORDER, format_i4c_value


PIB_RELEASE_URL = (
    "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2287039&lang=1&reg=48"
)
NCRB_TABLE_URL = "https://www.ncrb.mha.gov.in/uploads/files/TABLE9A12.pdf"
def _show_metric_row(items: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(items), gap="medium")
    for column, (label, value, context) in zip(columns, items):
        with column:
            metric_card(label, value, context)


def _ncrb_trend_chart(trend: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=trend["year"],
            y=trend["registered_cases"],
            mode="lines+markers",
            name="Registered cases",
            line={"color": COLORS["blue"], "width": 3},
            marker={
                "color": COLORS["cyan"],
                "size": 8,
                "line": {"color": COLORS["surface"], "width": 2},
            },
            fill="tozeroy",
            fillcolor="rgba(75, 159, 255, 0.08)",
            customdata=trend[["year_over_year_change_pct"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>Registered cases: %{y:,.0f}<br>"
                "Year-over-year change: %{customdata[0]:.1f}%<extra></extra>"
            ),
        )
    )
    year_min = int(trend["year"].min())
    year_max = int(trend["year"].max())
    figure.update_xaxes(title_text="Report year", dtick=1)
    figure.update_yaxes(title_text="NCRB registered cybercrime cases", rangemode="tozero")
    return style_plotly_figure(
        figure,
        title=f"All India registered cases · {year_min}–{year_max}",
    )


def _jurisdiction_chart(data: pd.DataFrame, year: int) -> go.Figure:
    ordered = data.sort_values("registered_cases", ascending=True)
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
            customdata=ordered[
                [
                    "region_type",
                    "population_2024_lakhs",
                    "crime_rate_2024_per_lakh",
                ]
            ].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>Registered cases: %{x:,.0f}<br>"
                "Area type: %{customdata[0]}<br>"
                "Population (2024 projection): %{customdata[1]:,.1f} lakh<br>"
                "NCRB 2024 rate: %{customdata[2]:.1f} per lakh<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.update_xaxes(title_text=f"Registered cases ({year})", rangemode="tozero")
    figure.update_yaxes(title_text=None)
    return style_plotly_figure(
        figure,
        title=f"Highest {len(data)} State/UT counts · {year}",
    )


def _crime_head_chart(data: pd.DataFrame, year: int) -> go.Figure:
    ordered = data.sort_values("registered_cases", ascending=True)
    figure = go.Figure(
        go.Bar(
            x=ordered["registered_cases"],
            y=ordered["crime_head"],
            orientation="h",
            marker={"color": COLORS["blue"], "line": {"width": 0}},
            hovertemplate=(
                "<b>%{y}</b><br>NCRB registered cases: %{x:,.0f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.update_xaxes(title_text=f"Registered cases ({year})", rangemode="tozero")
    figure.update_yaxes(title_text=None)
    return style_plotly_figure(
        figure,
        title=f"Leading detail crime heads · {year}",
    )


def _news_coverage_chart(monthly: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["unique_articles"],
            mode="lines",
            name="Unique article records",
            line={"color": COLORS["cyan"], "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(56, 217, 210, 0.07)",
            hovertemplate=(
                "<b>%{x|%b %Y}</b><br>"
                "Unique article records: %{y:,.0f}<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(title_text="Publication month", rangeslider_visible=False)
    figure.update_yaxes(title_text="Unique article records", rangemode="tozero")
    return style_plotly_figure(
        figure,
        title="Article coverage in the project sample",
    )


def _render_i4c_cards(i4c_data: pd.DataFrame) -> None:
    section_heading(
        "SEPARATE ADMINISTRATIVE SYSTEM",
        "I4C / NCRP financial-fraud statements",
        "Source-qualified aggregates; periods, units, and measures remain distinct.",
    )
    for start in range(0, len(I4C_MEASURE_ORDER), 3):
        measures = I4C_MEASURE_ORDER[start : start + 3]
        cards = []
        for measure in measures:
            row = get_i4c_measure(i4c_data, measure)
            value, period = format_i4c_value(row)
            cards.append((I4C_MEASURE_LABELS[measure], value, period))
        _show_metric_row(cards)
    source_note(
        "Complaints (2021–2025) are cumulative. Amount reported is not a verified final loss; "
        "lien and saved amounts are separate measures. The saved-amount statement is as of "
        "30 June 2026.",
        PIB_RELEASE_URL,
    )


def _render_source_overview(
    news_data: pd.DataFrame,
    state_data: pd.DataFrame,
    crime_data: pd.DataFrame,
    i4c_data: pd.DataFrame,
    metrics: OverviewMetrics,
) -> None:
    section_heading(
        "DATA PROVENANCE",
        "Four views, four different measurement units",
        "No artificial joins or combined totals: each section is interpreted against its source.",
    )
    news_shape = source_dimensions(news_data)
    state_shape = source_dimensions(state_data)
    crime_shape = source_dimensions(crime_data)
    i4c_shape = source_dimensions(i4c_data)
    date_range = "No valid publication dates"
    if metrics.news_date_min is not None and metrics.news_date_max is not None:
        date_range = (
            f"{metrics.news_date_min:%d %b %Y} – {metrics.news_date_max:%d %b %Y}"
        )
    columns = st.columns(4, gap="medium")
    with columns[0]:
        source_card(
            "News metadata sample",
            f"{news_shape['rows']:,} rows × {news_shape['columns']} columns. "
            f"{metrics.news_article_count:,} unique article records; {date_range}. "
            "Article volume is media coverage, not crime incidence.",
        )
    with columns[1]:
        source_card(
            "NCRB State/UT table",
            f"{state_shape['rows']} rows × {state_shape['columns']} columns, including "
            "published subtotal rows. State/UT comparisons use 36 jurisdiction rows; "
            "counts are registered cases.",
        )
    with columns[2]:
        source_card(
            "NCRB crime-head table",
            f"{crime_shape['rows']} rows × {crime_shape['columns']} columns. "
            "Detail categories are shown separately from section subtotals and the All India total.",
        )
    with columns[3]:
        source_card(
            "I4C aggregate statements",
            f"{i4c_shape['rows']} qualified statements. Cumulative/as-of complaint and "
            "amount measures are not an annual series or NCRB case counts.",
        )


def render_overview() -> None:
    """Render the fully wired dashboard landing page."""
    try:
        news_data = load_news_data()
        state_data, crime_data = load_ncrb_data()
        i4c_data = load_i4c_data()
        metrics = calculate_overview_metrics(news_data, state_data)
        monthly_coverage = get_news_monthly_coverage(news_data)
        ncrb_trend = get_ncrb_all_india_trend(state_data)
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        st.error(f"Overview data could not be loaded or validated: {escape(str(error))}")
        return

    page_header(
        "NATIONAL CYBER INTELLIGENCE · DATA OVERVIEW",
        APP_SUBTITLE,
        "A source-aware view of official registered cases, qualified financial-fraud "
        "aggregates, and media coverage. These datasets are separate measures—not a single "
        "incident count.",
    )

    latest_value = format_count(metrics.ncrb_latest_cases)
    latest_label = (
        f"Official NCRB registered cases · {metrics.ncrb_latest_year}"
        if metrics.ncrb_latest_year is not None
        else "Official NCRB registered cases"
    )
    yoy_value = (
        f"{metrics.ncrb_yoy_change_pct:+.1f}%"
        if metrics.ncrb_yoy_change_pct is not None
        else "Unavailable"
    )
    yoy_context = (
        f"{metrics.ncrb_previous_year} → {metrics.ncrb_latest_year}; "
        "change in published All India registered-case count"
        if metrics.ncrb_previous_year is not None
        and metrics.ncrb_latest_year is not None
        else "No comparable prior-year total in the source table"
    )
    date_range = "Date coverage unavailable"
    if metrics.news_date_min is not None and metrics.news_date_max is not None:
        date_range = (
            f"{metrics.news_date_min:%Y-%m-%d} to {metrics.news_date_max:%Y-%m-%d}"
        )
    _show_metric_row(
        [
            (
                latest_label,
                latest_value,
                "Published All India total · NCRB registered cases",
            ),
            ("Year-over-year change", yoy_value, yoy_context),
            (
                "States & Union Territories",
                format_count(metrics.ncrb_jurisdiction_count),
                "Unique State/UT jurisdiction rows, excluding official total rows",
            ),
            (
                "News coverage records",
                format_count(metrics.news_article_count),
                f"Unique article records · publication dates {date_range}",
            ),
        ]
    )

    _render_i4c_cards(i4c_data)

    section_heading(
        "INTERACTIVE ANALYSIS",
        "Official case trends and article coverage",
        "NCRB counts use the published All India total. The news series counts unique article IDs.",
    )
    left, right = st.columns((1.1, 0.9), gap="large")
    with left:
        if not ncrb_trend.empty:
            st.plotly_chart(
                _ncrb_trend_chart(ncrb_trend),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            source_note(
                "Registered cybercrime cases under the official scope; five annual "
                "observations, 2020–2024. The short series is descriptive.",
                NCRB_TABLE_URL,
            )
        else:
            st.info("No validated All India NCRB trend is available.")
    with right:
        if not monthly_coverage.empty:
            st.plotly_chart(
                _news_coverage_chart(monthly_coverage),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            source_note(
                "Unique article metadata records per month in the project news sample; "
                "this is media coverage, not cybercrime incidence. The latest month may be partial.",
            )
        else:
            st.info("No valid dated news article records are available.")

    if metrics.ncrb_latest_year is not None:
        latest_year = metrics.ncrb_latest_year
        jurisdictions = get_ncrb_jurisdiction_comparison(
            state_data,
            latest_year,
            limit=10,
        )
        crime_heads = get_ncrb_crime_head_comparison(
            crime_data,
            latest_year,
            limit=10,
        )
        section_heading(
            "REGISTERED-CASE COMPARISONS",
            f"State/UT and crime-head breakdown · {latest_year}",
            "Top counts only; jurisdiction counts are not per-capita risk rankings.",
        )
        state_column, crime_column = st.columns((1.05, 0.95), gap="large")
        with state_column:
            if not jurisdictions.empty:
                st.plotly_chart(
                    _jurisdiction_chart(jurisdictions, latest_year),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
                source_note(
                    "Official State/UT counts from the NCRB state-wise table. Hover includes "
                    "the source's 2024 projected population and rate when present.",
                    NCRB_TABLE_URL,
                )
            else:
                st.info("No jurisdiction rows are available for the latest NCRB year.")
        with crime_column:
            if not crime_heads.empty:
                st.plotly_chart(
                    _crime_head_chart(crime_heads, latest_year),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
                source_note(
                    "Detail crime-head rows only; section subtotals and the All India total "
                    "are excluded from the category chart.",
                    PIB_RELEASE_URL,
                )
            else:
                st.info("No detail crime-head rows are available for the latest NCRB year.")

    _render_source_overview(
        news_data,
        state_data,
        crime_data,
        i4c_data,
        metrics,
    )
    st.caption(
        "Project source definitions: DATA_SOURCES.md · official provenance: "
        f"{OFFICIAL_SOURCE_METADATA_PATH.name}. NCRB cases, I4C complaint/amount "
        "statements, and news article counts are never combined."
    )
