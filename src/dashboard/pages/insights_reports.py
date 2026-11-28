"""Executive findings, methodology, and downloadable project evidence."""

from html import escape
from pathlib import Path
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
from src.dashboard.config import COLORS, I4C_MEASURE_LABELS
from src.dashboard.news_service import load_geography_support_dataset
from src.dashboard.insights_service import (
    METHODOLOGY_STEPS,
    calculate_eda_findings,
    calculate_i4c_findings,
    calculate_ml_findings,
    calculate_news_findings,
    calculate_ncrb_findings,
    chart_export_availability,
    discover_reports,
    discover_visualizations,
    figure_to_html_bytes,
    i4c_chart_values,
    load_insight_sources,
    read_project_asset,
)


_LOAD_ERROR_TYPES = (
    FileNotFoundError,
    OSError,
    UnicodeError,
    ValueError,
    TypeError,
    KeyError,
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
)


def _header() -> None:
    page_header(
        "EXECUTIVE BRIEFING · SOURCE-VERIFIED FINDINGS",
        "Insights & Reports",
        "A final project briefing built from existing analytical tables, official "
        "source statements, article-coverage metadata, and saved experiment results. "
        "Each source keeps its own population, period, and counting unit.",
    )


def _count(value: Any) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{int(value):,}"


def _percent(value: Any, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{float(value):+,.{digits}f}%"


def _score(value: Any) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{float(value):.3f}"


def _value_text(value: Any, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def _chart_download(figure: go.Figure, key: str, title: str) -> None:
    styled = style_plotly_figure(figure, title=title)
    st.plotly_chart(
        styled,
        width="stretch",
        config={"displaylogo": False, "responsive": True},
        key=f"insights_chart_{key}",
    )
    st.download_button(
        "Download interactive HTML",
        data=figure_to_html_bytes(styled),
        file_name=f"cybertrace_{key}.html",
        mime="text/html",
        key=f"insights_chart_download_{key}",
        use_container_width=True,
    )


def _render_executive_summary(
    ncrb: dict[str, Any],
    i4c: dict[str, Any],
    news: dict[str, Any],
    ml: dict[str, Any],
) -> None:
    section_heading(
        "EXECUTIVE SUMMARY",
        "Four independent evidence streams",
        "Headline measures are drawn from their own source records; they are not added or "
        "used as substitutes for one another.",
    )
    latest = ncrb.get("latest_metrics")
    national_cases = latest.get("registered_cases") if latest else None
    latest_year = latest.get("year") if latest else None
    i4c_complaints = next(
        (
            item["display_value"]
            for item in i4c.get("cards", [])
            if item["measure"] == "financial_fraud_complaints"
        ),
        "Unavailable",
    )
    article_count = news.get("overview", {}).get("article_count")
    selected_metrics = ml.get("metrics", {}).get("selected") if ml.get("metrics") else {}
    metric_values = (
        (
            "Latest NCRB registered cases",
            _count(national_cases),
            f"All India · {latest_year or 'year unavailable'}",
        ),
        (
            "I4C financial-fraud complaints",
            i4c_complaints,
            "Qualified 2021–2025 aggregate statement",
        ),
        (
            "News article records",
            _count(article_count),
            "Coverage metadata; not incident counts",
        ),
        (
            "Saved model test accuracy",
            _score(selected_metrics.get("accuracy")),
            "Source-tone metadata experiment",
        ),
    )
    columns = st.columns(4, gap="medium")
    for column, (label, value, context) in zip(columns, metric_values):
        with column:
            metric_card(label, value, context)

    st.info(
        "Interpretation boundary: NCRB figures are registered cases; I4C figures are "
        "qualified portal/financial-fraud aggregates; news figures are article metadata. "
        "The saved ML experiment reproduces a source-supplied tone label and is not a "
        "fraud detector or cybercrime-incidence model."
    )


def _render_ncrb_findings(
    state_data: pd.DataFrame | None,
    crime_data: pd.DataFrame | None,
    findings: dict[str, Any],
    error: str | None,
) -> None:
    section_heading(
        "OFFICIAL NCRB",
        "Registered cybercrime cases",
        "Counts reported for the NCRB source scope. They are not a complete measure of "
        "cybercrime prevalence and are not comparable to I4C complaints or news articles.",
    )
    if error:
        st.warning(f"NCRB findings are unavailable: {error}")
        return
    if state_data is None or crime_data is None or findings["trend"].empty:
        st.info("No usable NCRB observations are available for this section.")
        return

    latest = findings["latest_metrics"]
    top_state = findings["highest_state"]
    top_head = findings["largest_crime_head"]
    cards = (
        ("Latest national count", _count(latest["registered_cases"]), str(latest["year"])),
        (
            "Year-over-year change",
            _percent(latest["year_over_year_change_pct"]),
            "Latest available report year",
        ),
        (
            "Highest reporting State/UT",
            top_state["state_ut"] if top_state else "Unavailable",
            _count(top_state["registered_cases"]) + " registered cases"
            if top_state
            else "No State/UT rows",
        ),
        (
            "Largest latest-year crime head",
            top_head["crime_head"] if top_head else "Unavailable",
            _count(top_head["registered_cases"]) + " registered cases"
            if top_head
            else "No detail rows",
        ),
    )
    columns = st.columns(4, gap="medium")
    for column, (label, value, context) in zip(columns, cards):
        with column:
            metric_card(label, str(value), context)

    trend = findings["trend"]
    trend_figure = go.Figure(
        go.Scatter(
            x=trend["year"],
            y=trend["registered_cases"],
            mode="lines+markers",
            name="All India registered cases",
            line={"color": COLORS["blue"], "width": 3},
            marker={"color": COLORS["cyan"], "size": 9},
            customdata=trend[["year_over_year_change_pct"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>Registered cases: %{y:,.0f}<br>"
                "Year-over-year change: %{customdata[0]:.2f}%<extra></extra>"
            ),
        )
    )
    trend_figure.update_xaxes(title_text="Report year", dtick=1)
    trend_figure.update_yaxes(title_text="Registered cases", rangemode="tozero")
    _chart_download(trend_figure, "ncrb_national_trend", "All India registered-case trend")

    left, right = st.columns(2, gap="large")
    with left:
        ranking = findings["ranking"].head(10).sort_values("registered_cases")
        rank_figure = go.Figure(
            go.Bar(
                x=ranking["registered_cases"],
                y=ranking["state_ut"],
                orientation="h",
                marker_color=COLORS["cyan"],
                hovertemplate="%{y}<br>Registered cases: %{x:,.0f}<extra></extra>",
            )
        )
        rank_figure.update_xaxes(title_text=f"Registered cases ({latest['year']})")
        rank_figure.update_yaxes(title_text=None)
        _chart_download(rank_figure, "ncrb_state_top10", "Top State/UT counts")
    with right:
        heads = findings["crime_heads"].dropna(subset=["registered_cases"]).head(10)
        head_figure = go.Figure(
            go.Bar(
                x=heads["registered_cases"],
                y=heads["crime_head"],
                orientation="h",
                marker_color=COLORS["blue"],
                hovertemplate="%{y}<br>Registered cases: %{x:,.0f}<extra></extra>",
            )
        )
        head_figure.update_layout(yaxis={"categoryorder": "total ascending"})
        head_figure.update_xaxes(title_text=f"Registered cases ({latest['year']})")
        head_figure.update_yaxes(title_text=None)
        _chart_download(head_figure, "ncrb_crime_heads", "Crime-head distribution")

    state_change = findings.get("largest_state_increase")
    national_change = findings.get("largest_national_increase")
    insight_text = []
    if national_change:
        insight_text.append(
            f"The largest absolute national year-to-year increase in the available "
            f"series was {_count(national_change['change_cases'])} registered cases "
            f"at {int(national_change['year'])}."
        )
    if state_change:
        insight_text.append(
            f"From {findings['years'][0]} to {findings['years'][-1]}, "
            f"{state_change['state_ut']} had the largest absolute State/UT increase "
            f"({_count(state_change['change_cases'])} registered cases)."
        )
    if top_state:
        insight_text.append(
            f"{top_state['state_ut']} reported the highest raw count in "
            f"{latest['year']}; this is not a population-adjusted risk ranking."
        )
    lowest_state = findings.get("lowest_state")
    if lowest_state:
        insight_text.append(
            f"{lowest_state['state_ut']} had the lowest reported State/UT count "
            f"({_count(lowest_state['registered_cases'])}) in {latest['year']}."
        )
    if insight_text:
        st.success(" ".join(insight_text))
    st.dataframe(
        findings["ranking"].head(10)[
            ["state_ut", "region_type", "registered_cases"]
        ],
        width="stretch",
        hide_index=True,
    )
    completeness = findings.get("crime_head_reconciliation")
    if completeness:
        st.caption(
            f"Latest crime-head detail reconciliation: "
            f"{'complete and matches' if completeness['reconciles'] else 'incomplete or does not match'} "
            f"the published All India total. {completeness['missing_detail_rows']} detail "
            "rows are unavailable in that year."
        )
    source_note(
        "Source: data/official/ncrb_state_wise_2020_2024.csv and "
        "data/official/ncrb_crime_heads_2020_2024.csv. Exclude official totals from "
        "jurisdiction rankings; case counts are not crime rates."
    )


def _i4c_figure(
    metrics: dict[str, dict[str, Any]],
    measure_names: tuple[str, ...],
    title: str,
    y_label: str,
) -> go.Figure:
    labels = [I4C_MEASURE_LABELS[name] for name in measure_names]
    values = [
        metrics[name]["value"] if metrics[name]["value"] is not None else 0
        for name in measure_names
    ]
    custom = [metrics[name]["formatted"] for name in measure_names]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[COLORS["cyan"], COLORS["blue"]][: len(labels)],
            customdata=custom,
            hovertemplate="%{x}<br>Source statement: %{customdata}<extra></extra>",
        )
    )
    figure.update_xaxes(title_text=None)
    figure.update_yaxes(title_text=y_label, rangemode="tozero")
    return style_plotly_figure(figure, title=title)


def _render_i4c_findings(data: pd.DataFrame | None, findings: dict[str, Any], error: str | None) -> None:
    section_heading(
        "I4C FINANCIAL-FRAUD AGGREGATES",
        "Qualified portal and financial statements",
        "Statements retain their source qualifiers, units, reporting period, and system. "
        "They are not NCRB registered-case totals.",
    )
    if error:
        st.warning(f"I4C statements are unavailable: {error}")
        return
    if data is None or data.empty or not findings["cards"]:
        st.info("No I4C aggregate statements are available.")
        return

    columns = st.columns(3, gap="medium")
    for index, item in enumerate(findings["cards"]):
        with columns[index % 3]:
            metric_card(
                I4C_MEASURE_LABELS.get(item["measure"], item["measure"]),
                item["display_value"],
                item["context"],
            )

    metrics = i4c_chart_values(data)
    st.caption(
        "Complaint and FIR statement values below retain the source's 'more than' "
        "qualifier and cover the 2021–2025 aggregate period. The saved-amount statement "
        "is a separate cumulative statement as of 30 June 2026."
    )
    count_measures = ("financial_fraud_complaints", "fir_registered")
    amount_measures = ("reported_financial_amount", "amount_marked_as_lien")
    available_counts = all(metrics[name]["value"] is not None for name in count_measures)
    available_amounts = all(metrics[name]["value"] is not None for name in amount_measures)
    left, right = st.columns(2, gap="large")
    if available_counts:
        with left:
            _chart_download(
                _i4c_figure(
                    metrics,
                    count_measures,
                    "Complaints and FIR statement values",
                    "Count stated in source",
                ),
                "i4c_complaints_firs",
                "I4C complaints and FIR statements",
            )
    else:
        with left:
            st.info("Complaint/FIR comparison is unavailable because a source measure is missing.")
    if available_amounts:
        with right:
            _chart_download(
                _i4c_figure(
                    metrics,
                    amount_measures,
                    "Reported amount and amount marked as lien",
                    "INR crore stated in source",
                ),
                "i4c_reported_lien",
                "I4C reported and lien amounts",
            )
    else:
        with right:
            st.info("Reported/lien comparison is unavailable because a source measure is missing.")

    saved = metrics.get("financial_amount_saved", {})
    if saved.get("value") is None:
        st.info("The saved-amount statement is unavailable.")
    else:
        saved_figure = go.Figure(
            go.Bar(
                x=["Amount reported as saved"],
                y=[saved["value"]],
                marker_color=COLORS["amber"],
                customdata=[saved["formatted"]],
                hovertemplate="%{x}<br>Source statement: %{customdata}<extra></extra>",
            )
        )
        saved_figure.update_yaxes(title_text="INR crore stated in source", rangemode="tozero")
        _chart_download(
            saved_figure,
            "i4c_saved_amount",
            "CFCFRMS amount reported as saved",
        )

    st.warning(
        "Complaints are not registered cases. Reported amounts, amounts marked as lien, "
        "and amounts reported as saved are distinct measures; lien is not synonymous with "
        "recovery. The 2021–2025 figures are aggregate statements, while the saved amount "
        "and its complaint count are reported as of 30 June 2026. No annual or state trend "
        "is inferred."
    )
    source_note(
        "Source: data/official/i4c_financial_fraud_aggregates.csv · "
        "NCRP/CFCFRMS statements in the cited PIB release."
    )


def _render_news_findings(
    news_data: pd.DataFrame | None,
    findings: dict[str, Any],
    error: str | None,
) -> None:
    section_heading(
        "NEWS COVERAGE",
        "Article metadata and reported themes",
        "These records describe news coverage. Article mentions and source-supplied tone "
        "are not verified incidents, victims, offenders, or sentiment derived from article text.",
    )
    if error:
        st.warning(f"News coverage is unavailable: {error}")
        return
    if news_data is None or news_data.empty:
        st.info("No article metadata records are available.")
        return

    overview = findings["overview"]
    date_range = (
        f"{overview['date_min']:%Y-%m-%d} – {overview['date_max']:%Y-%m-%d}"
        if overview["date_min"] is not None and overview["date_max"] is not None
        else "No valid dates"
    )
    top_theme = findings["top_theme"]
    top_org = findings["top_organisation"]
    cards = (
        ("Article records", _count(overview["article_count"]), date_range),
        ("Unique theme tags", _count(overview["unique_themes"]), "Semicolon-delimited metadata"),
        (
            "Most frequent theme",
            str(top_theme["value"]) if top_theme else "Unavailable",
            f"{_count(top_theme['article_count'])} article mentions"
            if top_theme
            else "No tagged themes",
        ),
        (
            "Most mentioned organisation",
            str(top_org["value"]) if top_org else "Unavailable",
            f"{_count(top_org['article_count'])} article mentions"
            if top_org
            else "No organisation tags",
        ),
    )
    columns = st.columns(4, gap="medium")
    for column, (label, value, context) in zip(columns, cards):
        with column:
            metric_card(label, value, context)

    time_series = findings["time_series"]
    yearly = time_series.get("yearly", pd.DataFrame())
    monthly = time_series.get("monthly", pd.DataFrame())
    left, right = st.columns(2, gap="large")
    if not yearly.empty:
        year_figure = go.Figure(
            go.Bar(
                x=yearly["year"],
                y=yearly["unique_articles"],
                marker_color=COLORS["blue"],
                customdata=yearly.get(
                    "complete_calendar_year",
                    pd.Series([False] * len(yearly)),
                ),
                hovertemplate=(
                    "Year: %{x}<br>Article records: %{y:,.0f}<br>"
                    "Complete year: %{customdata}<extra></extra>"
                ),
            )
        )
        year_figure.update_xaxes(title_text="Publication year", dtick=1)
        year_figure.update_yaxes(title_text="Unique article records")
        with left:
            _chart_download(year_figure, "news_yearly_coverage", "Yearly article coverage")
    else:
        with left:
            st.info("Yearly article coverage is unavailable.")
    if not monthly.empty:
        month_figure = go.Figure(
            go.Scatter(
                x=monthly["month"],
                y=monthly["unique_articles"],
                mode="lines",
                line={"color": COLORS["cyan"], "width": 2},
                hovertemplate="Month: %{x}<br>Article records: %{y:,.0f}<extra></extra>",
            )
        )
        month_figure.update_xaxes(title_text="Publication month")
        month_figure.update_yaxes(title_text="Unique article records")
        with right:
            _chart_download(month_figure, "news_monthly_coverage", "Monthly article coverage")
    else:
        with right:
            st.info("Monthly article coverage is unavailable.")

    themes = findings["themes"].head(10).sort_values("article_count")
    tones = findings["tones"]
    left, right = st.columns(2, gap="large")
    if not themes.empty:
        theme_figure = go.Figure(
            go.Bar(
                x=themes["article_count"],
                y=themes["value"],
                orientation="h",
                marker_color=COLORS["cyan"],
                hovertemplate="%{y}<br>Article mentions: %{x:,.0f}<extra></extra>",
            )
        )
        theme_figure.update_xaxes(title_text="Unique article mentions")
        theme_figure.update_yaxes(title_text=None)
        with left:
            _chart_download(theme_figure, "news_top_themes", "Most frequent reported themes")
    else:
        with left:
            st.info("No theme tags are available for comparison.")
    if not tones.empty:
        tone_figure = go.Figure(
            go.Pie(
                labels=tones["value"],
                values=tones["article_count"],
                hole=0.58,
                marker_colors=[COLORS["red"], COLORS["blue"], COLORS["cyan"]],
                hovertemplate="%{label}<br>Article records: %{value:,.0f}<br>"
                "Share of labelled records: %{percent}<extra></extra>",
            )
        )
        with right:
            _chart_download(tone_figure, "news_source_tone", "Source-supplied tone labels")
    else:
        with right:
            st.info("Source-supplied tone labels are unavailable.")

    if findings["top_country_label"]:
        country = findings["top_country_label"]
        st.success(
            f"Among article geography labels, the most frequent country label is "
            f"{country['value']} ({_count(country['article_count'])} article records). "
            "This is not an inferred incident or victim location."
        )
    if findings.get("top_tone"):
        tone = findings["top_tone"]
        st.caption(
            f"The most common observed source-supplied tone label is "
            f"{tone['value']} ({_count(tone['article_count'])} labelled article records). "
            "This is a metadata label, not a text-derived sentiment result."
        )
    if not yearly.empty and "complete_calendar_year" in yearly:
        incomplete = yearly.loc[~yearly["complete_calendar_year"].astype(bool), "year"].tolist()
        if incomplete:
            st.caption(
                "Partial calendar years are retained and labelled as incomplete: "
                + ", ".join(str(int(year)) for year in incomplete)
                + ". Avoid full-year comparisons for these rows."
            )

    with st.expander("Separate supporting geography aggregates", expanded=False):
        st.caption(
            "Each table is shown separately from the article sample. Its source-supplied "
            "population/denominator may differ; values are not joined, added, or treated as "
            "victim, offender, or incident locations."
        )
        for name in ("Countries", "Indian states", "US states", "Cities", "Continents"):
            try:
                aggregate = load_geography_support_dataset(name)
            except _LOAD_ERROR_TYPES as load_error:
                st.caption(f"{name}: unavailable ({load_error})")
                continue
            st.markdown(f"**{escape(name)} · {escape(name.lower())} aggregate table**")
            st.caption(
                f"Source file: { {'Countries': 'data/countries.csv', 'Indian states': 'data/states_india.csv', 'US states': 'data/states_us.csv', 'Cities': 'data/cities.csv', 'Continents': 'data/continents.csv'}[name] }"
            )
            st.dataframe(aggregate.head(10), width="stretch", hide_index=True)

    source_note(
        "Source: data/processed/cybercrime_cleaned.csv. Counts are unique article records "
        "or article-tag mentions; the available table contains metadata, not article title/body text."
    )


def _render_eda_findings(findings: dict[str, Any], error: str | None) -> None:
    section_heading(
        "EXPLORATORY DATA ANALYSIS",
        "Quality, distributions, and descriptive relationships",
        "Live quality checks and saved EDA tables are presented as diagnostics, not automatic "
        "cleaning decisions or causal evidence.",
    )
    if error:
        st.warning(f"Article EDA evidence is unavailable: {error}")
        return
    if not findings.get("available") or findings.get("quality") is None:
        st.info("No article records are available for the EDA summary.")
        return

    quality = findings["quality"]
    quality_metrics = (
        ("Article records", _count(quality["rows"]), "Processed news metadata"),
        ("Missing cells", _count(quality["missing_cells"]), "Reported, not imputed"),
        (
            "Exact duplicate rows",
            _count(quality["exact_duplicate_rows_keep_all"]),
            "All rows included in check",
        ),
        (
            "Invalid non-empty dates",
            _count(quality.get("invalid_nonempty_dates")),
            "Unavailable checks remain distinct",
        ),
    )
    columns = st.columns(4, gap="medium")
    for column, (label, value, context) in zip(columns, quality_metrics):
        with column:
            metric_card(label, value, context)
    total_cells = int(quality["rows"]) * int(quality["columns"])
    completeness = (
        (total_cells - int(quality["missing_cells"])) / total_cells * 100
        if total_cells
        else None
    )
    st.caption(
        f"Calculated cell completeness: {_value_text(completeness, 2)}%. "
        f"Date/month mismatches: {_count(quality.get('date_month_mismatch_rows'))}. "
        "Missing values are reported, not filled."
    )

    evidence = findings["evidence"]
    priority = evidence.get("priority_summary")
    if priority is not None and not priority.empty:
        row = priority.iloc[0]
        st.markdown(
            f"**Priority-score distribution (source scale undocumented):** "
            f"mean {_value_text(row.get('mean'))}, median {_value_text(row.get('median'))}, "
            f"standard deviation {_value_text(row.get('standard_deviation'))}, "
            f"IQR {_value_text(row.get('iqr'))} across "
            f"{_count(row.get('count'))} observed values."
        )
    outlier = evidence.get("priority_outlier_review")
    if outlier is not None and not outlier.empty:
        row = outlier.iloc[0]
        st.caption(
            f"The saved 1.5×IQR review flagged {_count(row['flagged_count'])} of "
            f"{_count(row['observed_count'])} priority values. These are review flags, "
            "not evidence of invalid values; no observations were removed."
        )

    left, right = st.columns(2, gap="large")
    missingness = evidence.get("missingness")
    if missingness is not None and not missingness.empty:
        sorted_missing = missingness.sort_values("missing_pct")
        missing_figure = go.Figure(
            go.Bar(
                x=sorted_missing["missing_pct"],
                y=sorted_missing["column"],
                orientation="h",
                marker_color=COLORS["amber"],
                hovertemplate="%{y}<br>Missing: %{x:.2f}%<extra></extra>",
            )
        )
        missing_figure.update_xaxes(title_text="Missing values (%)", rangemode="tozero")
        missing_figure.update_yaxes(title_text=None)
        with left:
            _chart_download(
                missing_figure,
                "eda_news_missingness",
                "Most-missing article metadata fields",
            )
        with right:
            st.dataframe(
                missingness[["column", "missing_count", "missing_pct"]],
                width="stretch",
                hide_index=True,
            )
    else:
        with left:
            st.info("Saved per-column missingness evidence is unavailable.")

    association = evidence.get("priority_year_association")
    if association is not None and not association.empty:
        st.markdown("**Saved article-metadata association**")
        st.dataframe(association, width="stretch", hide_index=True)
        st.caption(
            "The saved Spearman association is descriptive only; it does not establish "
            "causality. The priority scale itself is undocumented."
        )

    monthly_comparison = evidence.get("supporting_monthly_comparison")
    if monthly_comparison:
        st.markdown("**Supporting monthly aggregate vs. article sample**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Comparison": "Months compared",
                        "Value": monthly_comparison["months_compared"],
                    },
                    {
                        "Comparison": "Exact monthly count matches",
                        "Value": monthly_comparison["exact_monthly_count_matches"],
                    },
                    {
                        "Comparison": "Supporting aggregate total",
                        "Value": monthly_comparison["supporting_aggregate_total"],
                    },
                    {
                        "Comparison": "Unique article sample total",
                        "Value": monthly_comparison["sample_article_total"],
                    },
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        st.warning(
            "The supporting monthly aggregate does not reconcile to the primary article "
            "sample. The two datasets are retained separately; their populations and "
            "counting units are not assumed to match."
        )

    ncrb_association = evidence.get("ncrb_association")
    if ncrb_association is not None and not ncrb_association.empty:
        st.markdown("**NCRB State/UT associations (2024 source fields)**")
        st.dataframe(ncrb_association, width="stretch", hide_index=True)
        st.caption(
            "These are cross-sectional descriptive associations among official fields. "
            "They do not explain why jurisdictions differ and do not establish causation."
        )

    source_note(
        "Sources: live article quality checks and saved reports/eda/tables/*.csv. "
        "Supporting aggregate tables may have different populations and counting units."
    )


def _render_ml_findings(
    artifacts: dict[str, Any] | None,
    findings: dict[str, Any],
    error: str | None,
) -> None:
    section_heading(
        "MACHINE LEARNING",
        "Saved source-tone metadata experiment",
        "This is a coarse source-supplied label reproduction task using dates and metadata "
        "tags—not sentiment analysis, a fraud detector, or an actual cybercrime predictor.",
    )
    if error:
        st.warning(f"Saved ML experiment artifacts are unavailable: {error}")
        return
    if artifacts is None or not findings.get("available"):
        st.info("No saved ML evaluation artifacts are available.")
        return

    metadata = artifacts.get("selected_metadata", {})
    metrics = findings["metrics"]
    selected = metrics["selected"]
    baseline = metrics["baseline"]
    overview_cards = (
        ("Selected model", str(findings["selected_model"]), "Chosen by validation macro F1"),
        ("Feature count", _count(findings["feature_count"]), "Saved sparse metadata matrix"),
        ("Test accuracy", _score(selected.get("accuracy")), "Below majority-class baseline"),
        ("Majority baseline", _score(baseline.get("accuracy")), "Test accuracy"),
    )
    columns = st.columns(4, gap="medium")
    for column, (label, value, context) in zip(columns, overview_cards):
        with column:
            metric_card(label, value, context)

    test_metrics = pd.DataFrame(
        [
            {"Metric": "Accuracy", "Selected model": selected.get("accuracy"), "Majority baseline": baseline.get("accuracy")},
            {"Metric": "Balanced accuracy", "Selected model": selected.get("balanced_accuracy"), "Majority baseline": baseline.get("balanced_accuracy")},
            {"Metric": "Macro F1", "Selected model": selected.get("macro_f1"), "Majority baseline": baseline.get("macro_f1")},
            {"Metric": "Weighted F1", "Selected model": selected.get("weighted_f1"), "Majority baseline": baseline.get("weighted_f1")},
        ]
    )
    st.markdown("**Frozen test-set comparison**")
    st.dataframe(test_metrics, width="stretch", hide_index=True)

    comparison = findings["comparison"]
    if not comparison.empty:
        st.markdown("**Saved validation comparison**")
        st.dataframe(comparison, width="stretch", hide_index=True)
        validation_figure = go.Figure()
        validation_figure.add_trace(
            go.Bar(
                x=comparison["model"],
                y=comparison["validation_macro_f1"],
                marker_color=[
                    COLORS["cyan"] if selected_for_test else COLORS["blue"]
                    for selected_for_test in comparison["selected_for_test"]
                ],
                hovertemplate="%{x}<br>Validation macro F1: %{y:.3f}<extra></extra>",
            )
        )
        validation_figure.update_yaxes(title_text="Validation macro F1", rangemode="tozero")
        _chart_download(
            validation_figure,
            "ml_validation_comparison",
            "Saved model comparison · validation macro F1",
        )

    per_class = selected.get("per_class", {})
    if per_class:
        class_rows = [
            {
                "Source tone": label,
                "Precision": values.get("precision"),
                "Recall": values.get("recall"),
                "F1": values.get("f1"),
                "Test support": values.get("support"),
            }
            for label, values in per_class.items()
        ]
        st.markdown("**Held-out class-wise performance**")
        st.dataframe(pd.DataFrame(class_rows), width="stretch", hide_index=True)
    neutral = findings.get("neutral_metrics")
    if neutral:
        st.error(
            f"Neutral-class performance is weak: precision {_score(neutral.get('precision'))}, "
            f"recall {_score(neutral.get('recall'))}, F1 {_score(neutral.get('f1'))} on "
            f"{_count(neutral.get('support'))} held-out examples."
        )

    partitions = findings["partitions"]
    if not partitions.empty:
        st.markdown("**Frozen chronological partitions**")
        st.dataframe(partitions, width="stretch", hide_index=True)

    coefficients = findings["coefficients"]
    if not coefficients.empty and {"class", "direction", "rank", "feature", "coefficient"}.issubset(coefficients.columns):
        st.markdown("**Saved coefficient associations**")
        positive = coefficients.loc[
            coefficients["direction"].astype("string").str.casefold().eq("positive")
        ].sort_values(["class", "rank"]).groupby("class", sort=True).head(3)
        negative = coefficients.loc[
            coefficients["direction"].astype("string").str.casefold().eq("negative")
        ].sort_values(["class", "rank"]).groupby("class", sort=True).head(3)
        st.dataframe(
            pd.concat([positive, negative], ignore_index=True),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Linear model coefficients describe associations learned from supplied metadata; "
            "they are not causal explanations."
        )

    st.warning(
        "The target is a source-supplied coarse tone label; article title/body text is "
        "unavailable; neutral-class performance is weak; test accuracy is below the "
        "majority-class baseline. The experiment is not a fraud detector and does not "
        "predict actual cybercrime incidents."
    )
    st.caption(
        f"Selection metric: {metadata.get('selection_metric', 'Unavailable')}. "
        "The fixed test set was not used for model selection. No model was retrained on this page."
    )
    source_note(
        "Sources: reports/models/final_test_metrics.json, validation_model_comparison.csv, "
        "model_coefficient_rankings.csv, and the saved experiment metadata."
    )


def _render_methodology() -> None:
    section_heading(
        "METHODOLOGY",
        "From source acquisition to dashboard",
        "A concise summary of the implemented project workflow and its auditable source files.",
    )
    for index, step in enumerate(METHODOLOGY_STEPS, start=1):
        with st.expander(f"{index:02d} · {step['title']}", expanded=index == 1):
            st.write(step["detail"])
            st.caption(f"Evidence: {step['source']}")


def _render_limitations() -> None:
    section_heading(
        "INTERPRETATION LIMITS",
        "What these findings do—and do not—measure",
    )
    st.warning(
        "NCRB counts are registered cases, not all cybercrime incidents. I4C statistics "
        "are qualified portal complaint and financial-fraud aggregates. News statistics "
        "measure article metadata and coverage, not crime incidence."
    )
    st.warning(
        "Article title/body text is unavailable; the tone field is a source-supplied label. "
        "The saved experiment is not validated sentiment analysis, a fraud detector, or an "
        "actual cybercrime prediction system. Neutral-class performance is weak."
    )
    st.info(
        "Supporting aggregate datasets may represent different populations and counting "
        "units. Correlation does not establish causation. Raw State/UT case counts are not "
        "crime rates; use only explicitly sourced rates and their reporting years."
    )


def _render_report_downloads() -> None:
    section_heading(
        "DOWNLOAD CENTER",
        "Reports and source documentation",
        "Existing reports are offered as read-only downloads. A missing file is shown as "
        "unavailable rather than replaced with a generated or success-shaped placeholder.",
    )
    reports = discover_reports()
    report_table = pd.DataFrame(
        [
            {
                "Report": report.title,
                "Category": report.category,
                "Status": "Available" if report.available else "Unavailable",
                "File": report.relative_path,
            }
            for report in reports
        ]
    )
    st.dataframe(report_table, width="stretch", hide_index=True)
    categories = sorted({entry.category for entry in reports})
    for category in categories:
        with st.expander(category, expanded=False):
            for entry in (item for item in reports if item.category == category):
                st.markdown(f"**{escape(entry.title)}**")
                st.caption(entry.description)
                if not entry.available:
                    st.caption(f"Unavailable: `{entry.relative_path}` was not found.")
                    continue
                try:
                    contents = read_project_asset(entry.relative_path)
                except _LOAD_ERROR_TYPES as error:
                    st.error(f"Could not read {entry.relative_path}: {error}")
                    continue
                st.download_button(
                    f"Download {entry.title}",
                    data=contents,
                    file_name=Path(entry.relative_path).name,
                    mime="text/markdown",
                    key=f"report_download_{entry.relative_path.replace('/', '_')}",
                    use_container_width=True,
                )


def _render_visualization_downloads() -> None:
    section_heading(
        "CHART EXPORTS",
        "Existing visualizations and interactive exports",
        "Interactive charts on this page can be downloaded as HTML. Existing PNGs are "
        "provided directly; no source chart is overwritten or reconstructed as a static image.",
    )
    availability = chart_export_availability()
    st.caption(
        f"Interactive HTML export: {'available' if availability['html'] else 'unavailable'} · "
        f"Plotly static PNG renderer: "
        f"{'available' if availability['plotly_png_renderer'] else 'unavailable'} · "
        f"Existing PNG files: {availability['existing_png_count']:,}"
    )
    st.caption(
        "When static PNG rendering is unavailable, the page still offers existing PNG files "
        "and interactive HTML exports from the displayed figures."
    )

    visualizations = discover_visualizations()
    categories = sorted({entry.category for entry in visualizations})
    for category in categories:
        with st.expander(f"{category} · existing PNGs", expanded=False):
            for entry in (item for item in visualizations if item.category == category):
                st.markdown(f"**{escape(entry.title)}**")
                st.caption(f"{entry.description} · `{entry.relative_path}`")
                try:
                    contents = read_project_asset(entry.relative_path)
                except _LOAD_ERROR_TYPES as error:
                    st.error(f"Could not read {entry.relative_path}: {error}")
                    continue
                st.download_button(
                    f"Download {entry.title} PNG",
                    data=contents,
                    file_name=Path(entry.relative_path).name,
                    mime="image/png",
                    key=f"figure_download_{entry.relative_path.replace('/', '_')}",
                    use_container_width=True,
                )


def render_insights_reports() -> None:
    """Render the final source-aware executive briefing and download center."""
    _header()
    sources = load_insight_sources()
    data = sources["data"]
    errors = sources["errors"]

    ncrb_findings: dict[str, Any] = {}
    state_data: pd.DataFrame | None = None
    crime_data: pd.DataFrame | None = None
    if "ncrb" in data:
        state_data, crime_data = data["ncrb"]
        ncrb_findings = calculate_ncrb_findings(state_data, crime_data)
    else:
        ncrb_findings = calculate_ncrb_findings(pd.DataFrame(), pd.DataFrame())

    i4c_data = data.get("i4c")
    i4c_findings = calculate_i4c_findings(
        i4c_data if i4c_data is not None else pd.DataFrame()
    )
    news_data = data.get("news")
    news_findings = calculate_news_findings(
        news_data if news_data is not None else pd.DataFrame()
    )
    eda_findings = calculate_eda_findings(
        news_data if news_data is not None else pd.DataFrame(),
        sources["eda_tables"],
    )
    ml_artifacts = data.get("ml")
    ml_findings = calculate_ml_findings(ml_artifacts)

    _render_executive_summary(
        ncrb_findings,
        i4c_findings,
        news_findings,
        ml_findings,
    )
    st.markdown("")
    tabs = st.tabs(
        [
            "Official NCRB",
            "I4C financial fraud",
            "News coverage",
            "EDA findings",
            "Machine learning",
        ]
    )
    with tabs[0]:
        _render_ncrb_findings(
            state_data,
            crime_data,
            ncrb_findings,
            errors.get("ncrb"),
        )
    with tabs[1]:
        _render_i4c_findings(i4c_data, i4c_findings, errors.get("i4c"))
    with tabs[2]:
        _render_news_findings(news_data, news_findings, errors.get("news"))
    with tabs[3]:
        _render_eda_findings(eda_findings, errors.get("news"))
    with tabs[4]:
        _render_ml_findings(ml_artifacts, ml_findings, errors.get("ml"))

    _render_methodology()
    _render_limitations()
    _render_report_downloads()
    _render_visualization_downloads()
