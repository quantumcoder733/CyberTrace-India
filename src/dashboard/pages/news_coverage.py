"""Interactive analysis of article metadata and news-coverage tags."""

from html import escape
import math
from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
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
from src.dashboard.news_service import (
    GEOGRAPHY_SUPPORT_DATASETS,
    TAG_SUPPORT_DATASETS,
    article_time_series,
    available_news_years,
    filter_news_articles,
    geographic_frequency,
    load_geography_support_dataset,
    load_processed_news_data,
    load_tag_support_dataset,
    news_overview,
    organisation_frequency,
    theme_by_year,
    theme_frequency,
    tone_by_year,
    tone_distribution,
    tone_label_distribution,
    weekday_frequency,
)


_DISPLAY_COLUMNS = (
    "date",
    "country",
    "state",
    "city",
    "continent",
    "tone",
    "tone_label",
    "themes",
    "organisations",
    "priority",
    "keywords",
    "places",
    "matched_terms",
)


def _header() -> None:
    page_header(
        "MEDIA INTELLIGENCE · ARTICLE METADATA",
        "News Coverage",
        "Explore article-volume patterns, reported themes, mentioned "
        "organisations, source-supplied tone labels, and attached geography. "
        "This dataset describes news coverage—not verified cybercrime incidents.",
    )


def _date_range(
    stats: dict[str, Any],
) -> tuple[date, date] | None:
    first, last = stats["date_min"], stats["date_max"]
    if first is None or last is None:
        return None
    return first.date(), last.date()


def _render_filters(data: pd.DataFrame) -> pd.DataFrame:
    stats = news_overview(data)
    date_limits = _date_range(stats)
    years = available_news_years(data)
    themes = theme_frequency(data)
    countries = geographic_frequency(data, "country")
    tones = tone_distribution(data)

    section_heading(
        "ARTICLE METADATA FILTERS",
        "Focus the coverage sample",
        "Filters apply to article metadata only. Theme values are semicolon-separated source tags.",
    )
    with st.expander("Date, year, theme, country, tone, and search", expanded=True):
        date_col, year_col = st.columns((1.1, 0.9), gap="medium")
        with date_col:
            if date_limits:
                date_selection = st.date_input(
                    "Publication date range",
                    value=date_limits,
                    min_value=date_limits[0],
                    max_value=date_limits[1],
                    key="news_date_range",
                )
            else:
                date_selection = ()
                st.caption("No parseable publication dates are available.")
        with year_col:
            selected_years = st.multiselect(
                "Publication year",
                options=years,
                format_func=str,
                key="news_year_filter",
            )

        theme_col, country_col = st.columns(2, gap="medium")
        with theme_col:
            selected_themes = st.multiselect(
                "Reported theme tags",
                options=themes["value"].tolist(),
                key="news_theme_filter",
                help="An article is included if it contains any selected tag.",
            )
        with country_col:
            selected_countries = st.multiselect(
                "Country metadata label",
                options=countries["value"].tolist(),
                key="news_country_filter",
            )

        tone_col, search_col = st.columns((0.7, 1.3), gap="medium")
        with tone_col:
            selected_tones = st.multiselect(
                "Source-supplied coarse tone",
                options=tones["value"].tolist(),
                key="news_tone_filter",
            )
        with search_col:
            search_text = st.text_input(
                "Search article metadata",
                placeholder="Search themes, organisations, places, or labels",
                key="news_metadata_search",
            )

    start_date = end_date = None
    if isinstance(date_selection, (tuple, list)):
        if len(date_selection) == 2:
            start_date, end_date = date_selection
        elif len(date_selection) == 1:
            start_date = end_date = date_selection[0]
    return filter_news_articles(
        data,
        start_date=start_date,
        end_date=end_date,
        years=selected_years,
        themes=selected_themes,
        countries=selected_countries,
        tones=selected_tones,
        search_text=search_text,
    )


def _render_metrics(data: pd.DataFrame) -> None:
    stats = news_overview(data)
    date_label = "No valid publication dates"
    if stats["date_min"] is not None and stats["date_max"] is not None:
        date_label = (
            f"{stats['date_min']:%Y-%m-%d} to {stats['date_max']:%Y-%m-%d}"
        )
    values = (
        ("Articles", f"{stats['article_count']:,}", "Unique article metadata records"),
        ("Date range", date_label, "Publication dates in selected records"),
        ("Theme tags", f"{stats['unique_themes']:,}", "Distinct semicolon-separated labels"),
        ("Countries", f"{stats['unique_countries']:,}", "Distinct observed country labels"),
    )
    columns = st.columns(len(values), gap="medium")
    for column, (label, value, context) in zip(columns, values):
        with column:
            metric_card(label, value, context)


def _render_coverage_charts(data: pd.DataFrame) -> None:
    section_heading(
        "COVERAGE OVER TIME",
        "Yearly, monthly, and weekday article volume",
        "Counts represent unique article records in the current selection, not crime incidents.",
    )
    series = article_time_series(data)
    yearly = series["yearly"]
    monthly = series["monthly"]
    left, right = st.columns((1, 1), gap="large")
    with left:
        if yearly.empty:
            st.info("No dated article records are available for a yearly comparison.")
        else:
            figure = px.bar(
                yearly,
                x="year",
                y="unique_articles",
                color_discrete_sequence=[COLORS["blue"]],
                hover_data={
                    "months_observed": True,
                    "complete_calendar_year": True,
                },
                labels={
                    "year": "Publication year",
                    "unique_articles": "News articles",
                    "months_observed": "Months represented",
                    "complete_calendar_year": "12 observed months",
                },
            )
            figure.update_xaxes(dtick=1)
            figure.update_yaxes(title_text="Unique article records", rangemode="tozero")
            st.plotly_chart(
                style_plotly_figure(figure, title="Yearly news-article coverage"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
    with right:
        if monthly.empty:
            st.info("No dated article records are available for a monthly comparison.")
        else:
            figure = go.Figure(
                go.Scatter(
                    x=monthly["month"],
                    y=monthly["unique_articles"],
                    mode="lines+markers",
                    name="Article records",
                    line={"color": COLORS["cyan"], "width": 2.5},
                    marker={"size": 6},
                    hovertemplate=(
                        "<b>%{x|%b %Y}</b><br>News articles: %{y:,.0f}<extra></extra>"
                    ),
                )
            )
            figure.update_xaxes(title_text="Publication month")
            figure.update_yaxes(title_text="Unique article records", rangemode="tozero")
            st.plotly_chart(
                style_plotly_figure(figure, title="Monthly news-article coverage"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
    st.caption(
        "The full source spans 2019-01-01 to 2026-07-23; 2026 is a partial year and "
        "July is a partial month. User-selected date ranges can also produce partial periods."
    )

    weekdays = weekday_frequency(data)
    if weekdays.empty:
        st.info("Weekday distribution is unavailable for the current selection.")
    else:
        figure = px.bar(
            weekdays,
            x="weekday",
            y="article_count",
            color_discrete_sequence=[COLORS["blue"]],
            labels={"weekday": "Publication weekday", "article_count": "News articles"},
        )
        figure.update_yaxes(title_text="Unique article records", rangemode="tozero")
        st.plotly_chart(
            style_plotly_figure(figure, title="Article coverage by weekday"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )


def _render_theme_analysis(data: pd.DataFrame) -> None:
    section_heading(
        "REPORTED THEMES",
        "Article theme-tag frequency and coverage over time",
        "Each semicolon-separated theme tag is counted once per unique article.",
    )
    frequency = theme_frequency(data)
    if frequency.empty:
        st.info("Theme tags are unavailable for the current selection.")
        return
    left, right = st.columns((1, 1), gap="large")
    with left:
        top = frequency.head(15).sort_values("article_count")
        figure = px.bar(
            top,
            x="article_count",
            y="value",
            orientation="h",
            color_discrete_sequence=[COLORS["cyan"]],
            labels={"value": "Reported theme tag", "article_count": "News articles"},
        )
        st.plotly_chart(
            style_plotly_figure(figure, title="Most frequently reported themes"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
    with right:
        trend_options = frequency.head(30)["value"].tolist()
        default_themes = trend_options[: min(3, len(trend_options))]
        selected = st.multiselect(
            "Compare theme mentions by year",
            options=trend_options,
            default=default_themes,
            key="news_theme_trend_selection",
        )
        trend = theme_by_year(data, selected)
        if trend.empty:
            st.info("Select one or more available theme tags to compare yearly mentions.")
        else:
            figure = px.line(
                trend,
                x="year",
                y="article_count",
                color="value",
                markers=True,
                labels={
                    "year": "Publication year",
                    "article_count": "News articles",
                    "value": "Reported theme",
                },
            )
            figure.update_xaxes(dtick=1)
            figure.update_yaxes(title_text="Unique article records", rangemode="tozero")
            st.plotly_chart(
                style_plotly_figure(figure, title="Selected theme-tag mentions by year"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
    with st.expander("Theme-tag frequency table"):
        st.dataframe(frequency, width="stretch", hide_index=True, height=300)


def _render_organisation_analysis(data: pd.DataFrame) -> None:
    section_heading(
        "ORGANISATION MENTIONS",
        "Organisations appearing in article metadata",
        "Counts describe semicolon-separated organisation tags in the selected news records.",
    )
    frequency = organisation_frequency(data)
    if frequency.empty:
        st.info("Organisation tags are unavailable for the current selection.")
        return
    top = frequency.head(15).sort_values("article_count")
    figure = px.bar(
        top,
        x="article_count",
        y="value",
        orientation="h",
        color_discrete_sequence=[COLORS["blue"]],
        labels={"value": "Organisation tag", "article_count": "News articles"},
    )
    st.plotly_chart(
        style_plotly_figure(figure, title="Most mentioned organisations"),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
    )
    with st.expander("Organisation frequency table"):
        st.dataframe(frequency, width="stretch", hide_index=True, height=300)


def _render_supporting_tag_aggregates() -> None:
    section_heading(
        "SEPARATE SUPPORTING AGGREGATES",
        "Explore pre-aggregated theme and organisation tables",
        "The supporting CSVs state a 2023–2026 period; they are not merged or reconciled with the filtered primary sample.",
    )
    name = st.selectbox(
        "Supporting tag dataset",
        options=list(TAG_SUPPORT_DATASETS),
        key="news_tag_support_dataset",
    )
    try:
        support = load_tag_support_dataset(name)
    except (FileNotFoundError, OSError, TypeError, ValueError, pd.errors.ParserError) as error:
        st.warning(f"Supporting tag table is unavailable: {escape(str(error))}")
        return
    relative_path, label_column = TAG_SUPPORT_DATASETS[name]
    expected = {label_column, "articles_2023_2026"}
    if not expected.issubset(support.columns):
        st.warning(
            f"`{relative_path}` does not contain the expected label and "
            "`articles_2023_2026` columns."
        )
        return
    support = support.copy()
    support["articles_2023_2026"] = pd.to_numeric(
        support["articles_2023_2026"],
        errors="coerce",
    )
    support = support.dropna(subset=[label_column, "articles_2023_2026"]).sort_values(
        "articles_2023_2026",
        ascending=False,
    )
    if support.empty:
        st.info(f"No usable rows are available in `{relative_path}`.")
        return
    chart = support.head(15).sort_values("articles_2023_2026")
    figure = px.bar(
        chart,
        x="articles_2023_2026",
        y=label_column,
        orientation="h",
        color_discrete_sequence=[COLORS["cyan"]],
        labels={
            label_column: name,
            "articles_2023_2026": "Count as supplied (2023–2026)",
        },
    )
    st.plotly_chart(
        style_plotly_figure(figure, title=f"{name} · supporting aggregate table"),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
    )
    with st.expander(f"Rows from {relative_path}"):
        st.dataframe(support, width="stretch", hide_index=True)
    source_note(
        f"Source file: {relative_path}. The CSV's count, share, and lift fields are shown "
        "as supplied; their denominator and relationship to the primary sample are not "
        "independently established here."
    )


def _render_tone_analysis(data: pd.DataFrame) -> None:
    section_heading(
        "SOURCE-SUPPLIED TONE METADATA",
        "Tone labels across article coverage",
        "These labels are supplied by the source. Article title/body text is unavailable, so this is not validated sentiment analysis.",
    )
    tone = tone_distribution(data)
    if tone.empty:
        st.info("No source-supplied coarse tone values are available for this selection.")
    else:
        left, right = st.columns((0.9, 1.1), gap="large")
        with left:
            figure = go.Figure(
                go.Pie(
                    labels=tone["value"],
                    values=tone["article_count"],
                    hole=0.62,
                    marker={"colors": [COLORS["red"], COLORS["cyan"], COLORS["blue"]]},
                    sort=False,
                    hovertemplate="<b>%{label}</b><br>Articles: %{value:,}<br>%{percent}<extra></extra>",
                )
            )
            st.plotly_chart(
                style_plotly_figure(figure, title="Coarse source tone distribution"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
        with right:
            yearly = tone_by_year(data)
            if yearly.empty:
                st.info("Tone-by-year comparison is unavailable for this selection.")
            else:
                figure = px.bar(
                    yearly,
                    x="year",
                    y="share_pct",
                    color="tone",
                    barmode="stack",
                    color_discrete_map={
                        "negative": COLORS["red"],
                        "neutral": COLORS["muted"],
                        "positive": COLORS["cyan"],
                    },
                    labels={
                        "year": "Publication year",
                        "share_pct": "Share of tone-labelled articles (%)",
                        "tone": "Source tone label",
                    },
                )
                figure.update_xaxes(dtick=1)
                figure.update_yaxes(
                    title_text="Share of tone-labelled article records (%)",
                    range=[0, 100],
                )
                st.plotly_chart(
                    style_plotly_figure(figure, title="Source tone shares by year"),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
        st.caption(
            "Yearly shares use records with a non-missing coarse tone value for that year; "
            "unlabelled articles are excluded from the share denominator."
        )

    fine_labels = tone_label_distribution(data)
    if not fine_labels.empty:
        figure = px.bar(
            fine_labels.sort_values("article_count"),
            x="article_count",
            y="value",
            orientation="h",
            color_discrete_sequence=[COLORS["amber"]],
            labels={"value": "Source tone_label", "article_count": "News articles"},
        )
        st.plotly_chart(
            style_plotly_figure(figure, title="Detailed source-supplied tone labels"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )


def _render_article_geography(data: pd.DataFrame) -> None:
    section_heading(
        "GEOGRAPHICAL COVERAGE",
        "Labels attached to news article records",
        "Country, continent, State, and city are article metadata labels—not verified victim, offender, incident, or police-jurisdiction locations.",
    )
    field_labels = {
        "country": "Country",
        "state": "State",
        "city": "City",
        "continent": "Continent",
    }
    available_fields = [
        field for field in field_labels if field in data.columns
    ]
    if not available_fields:
        st.info("No recognized geography-label fields are available.")
    else:
        field = st.selectbox(
            "Article metadata geography field",
            options=available_fields,
            format_func=lambda value: field_labels[value],
            key="news_article_geography_field",
        )
        frequency = geographic_frequency(data, field)
        if frequency.empty:
            st.info(f"No `{field}` labels are available for the current selection.")
        else:
            top = frequency.head(15).sort_values("article_count")
            figure = px.bar(
                top,
                x="article_count",
                y="value",
                orientation="h",
                color_discrete_sequence=[COLORS["cyan"]],
                labels={"value": field_labels[field], "article_count": "News articles"},
            )
            st.plotly_chart(
                style_plotly_figure(
                    figure,
                    title=f"Most frequent {field_labels[field].lower()} labels in article metadata",
                ),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )

    section_heading(
        "SEPARATE SUPPORTING AGGREGATES",
        "Explore geography reference tables",
        "These pre-aggregated CSVs are displayed independently; they are not joined to the filtered article records.",
    )
    support_name = st.selectbox(
        "Supporting geography dataset",
        options=list(GEOGRAPHY_SUPPORT_DATASETS),
        key="news_geography_support_dataset",
    )
    try:
        support = load_geography_support_dataset(support_name)
    except (FileNotFoundError, OSError, TypeError, ValueError, pd.errors.ParserError) as error:
        st.warning(f"Supporting geography table is unavailable: {escape(str(error))}")
        return
    relative_path, label_column = GEOGRAPHY_SUPPORT_DATASETS[support_name]
    if not {label_column, "articles_2023_2026"}.issubset(support.columns):
        st.warning(
            f"`{relative_path}` does not contain the expected label and "
            "`articles_2023_2026` columns."
        )
        return
    support = support.copy()
    support["articles_2023_2026"] = pd.to_numeric(
        support["articles_2023_2026"],
        errors="coerce",
    )
    support = support.dropna(subset=[label_column, "articles_2023_2026"]).sort_values(
        "articles_2023_2026",
        ascending=False,
    )
    if support.empty:
        st.info(f"No usable rows are available in `{relative_path}`.")
        return
    chart = support.head(15).sort_values("articles_2023_2026")
    figure = px.bar(
        chart,
        x="articles_2023_2026",
        y=label_column,
        orientation="h",
        color_discrete_sequence=[COLORS["blue"]],
        labels={
            label_column: support_name,
            "articles_2023_2026": "Article count as supplied (2023–2026)",
        },
    )
    st.plotly_chart(
        style_plotly_figure(
            figure,
            title=f"{support_name} · supporting aggregate table",
        ),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
    )
    with st.expander(f"Rows from {relative_path}"):
        st.dataframe(support, width="stretch", hide_index=True)
    source_note(
        f"Source file: {relative_path}. The CSV labels its count field "
        "`articles_2023_2026`; its relation to the main filtered sample is not established "
        "here. Geography remains article-label metadata, not verified incident location."
    )


def _render_table(data: pd.DataFrame) -> None:
    section_heading(
        "ARTICLE METADATA EXPLORER",
        "Inspect filtered records",
        "The inspected schema contains metadata and tags, but no article title or body text.",
    )
    if data.empty:
        st.info("No article records match the current filters.")
        return
    safe_columns = [
        str(column)
        for column in data.columns
        if column not in {"article_id", "api_url"}
    ]
    defaults = [column for column in _DISPLAY_COLUMNS if column in safe_columns]
    controls, columns_control = st.columns((0.7, 1.3), gap="medium")
    with controls:
        page_size = st.selectbox(
            "Rows per page",
            options=(10, 25, 50, 100),
            index=1,
            key="news_page_size",
        )
    with columns_control:
        visible_columns = st.multiselect(
            "Metadata columns",
            options=safe_columns,
            default=defaults,
            key="news_visible_columns",
        )
    if not visible_columns:
        st.info("Select at least one metadata column to display.")
        return
    page_count = max(1, math.ceil(len(data) / page_size))
    page = st.number_input(
        "Page",
        min_value=1,
        max_value=page_count,
        value=1,
        step=1,
        key="news_page_number",
    )
    start = (int(page) - 1) * page_size
    page_data = data.iloc[start : start + page_size].loc[:, visible_columns]
    st.dataframe(
        page_data,
        width="stretch",
        hide_index=True,
        height=440,
    )
    st.caption(
        f"Showing {start + 1:,}–{min(start + len(page_data), len(data)):,} "
        f"of {len(data):,} filtered article records."
    )
    st.download_button(
        "Download selected metadata columns as CSV",
        data=data.loc[:, visible_columns].to_csv(index=False).encode("utf-8"),
        file_name="cybertrace_news_coverage_filtered.csv",
        mime="text/csv",
        key="news_filtered_download",
    )


def render_news_coverage() -> None:
    """Render the metadata-only news coverage analysis page."""
    _header()
    try:
        data = load_processed_news_data()
    except (FileNotFoundError, OSError, UnicodeError, TypeError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Processed news metadata could not be loaded: {escape(str(error))}")
        return
    if data.empty:
        st.info("The processed news metadata dataset has no article records.")
        return

    source_note(
        "Primary source: data/processed/cybercrime_cleaned.csv "
        "(24,600 article metadata rows; no title/body field). The source is read-only. "
        "Article volume is coverage, not cybercrime incidence."
    )
    filtered = _render_filters(data)
    _render_metrics(filtered)
    if filtered.empty:
        st.info("No article metadata matches the selected filters.")
        _render_table(filtered)
        return
    _render_coverage_charts(filtered)
    _render_theme_analysis(filtered)
    _render_organisation_analysis(filtered)
    _render_supporting_tag_aggregates()
    _render_tone_analysis(filtered)
    _render_article_geography(filtered)
    _render_table(filtered)
