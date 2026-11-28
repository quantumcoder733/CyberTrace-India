"""Financial-fraud intelligence page for qualified I4C/NCRP aggregates."""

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
from src.dashboard.config import COLORS, I4C_MEASURE_LABELS
from src.dashboard.data_service import get_i4c_measure, load_i4c_data
from src.dashboard.financial_service import (
    I4C_MEASURE_ORDER,
    extract_i4c_metrics,
    format_i4c_value,
    numeric_i4c_value,
)


_OFFICIAL_SOURCE_URL = (
    "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2287039&lang=1&reg=48"
)


def _header() -> None:
    page_header(
        "I4C · NCRP · CFCFRMS AGGREGATES",
        "Financial Fraud Intelligence",
        "Review source-qualified complaint, FIR, and monetary statements. "
        "Each measure retains its own period, unit, qualifier, and administrative "
        "meaning; these are not NCRB registered-case counts.",
    )


def _render_metrics(statements: pd.DataFrame) -> None:
    available = {str(row["measure"]): row for _, row in statements.iterrows()}
    if not available:
        st.info("No I4C financial-fraud measures are available in the source file.")
        return

    section_heading(
        "QUALIFIED SOURCE STATEMENTS",
        "Reported I4C and CFCFRMS measures",
        "The source says “more than”; values are lower-bound statements, not exact totals.",
    )
    ordered = [measure for measure in I4C_MEASURE_ORDER if measure in available]
    for offset in range(0, len(ordered), 3):
        measures = ordered[offset : offset + 3]
        columns = st.columns(len(measures), gap="medium")
        for column, measure in zip(columns, measures):
            row = available[measure]
            value, context = format_i4c_value(row)
            with column:
                metric_card(
                    I4C_MEASURE_LABELS.get(measure, measure.replace("_", " ").title()),
                    value,
                    context,
                )


def _statement_chart(
    statements: pd.DataFrame,
    measures: tuple[str, ...],
    *,
    title: str,
    unit_label: str,
    colors: tuple[str, ...] | None = None,
) -> go.Figure | None:
    rows: list[tuple[str, float, str]] = []
    for measure in measures:
        row = get_i4c_measure(statements, measure)
        value = numeric_i4c_value(statements, measure)
        if row is None or value is None:
            continue
        formatted, _ = format_i4c_value(row)
        rows.append((I4C_MEASURE_LABELS.get(measure, measure), value, formatted))
    if not rows:
        return None

    palette = colors or (COLORS["blue"], COLORS["cyan"], COLORS["amber"])
    figure = go.Figure(
        go.Bar(
            x=[row[0] for row in rows],
            y=[row[1] for row in rows],
            text=[row[2] for row in rows],
            textposition="outside",
            marker_color=[palette[index % len(palette)] for index in range(len(rows))],
            customdata=[[row[2]] for row in rows],
            hovertemplate="<b>%{x}</b><br>Source statement: %{customdata[0]}<extra></extra>",
            showlegend=False,
        )
    )
    figure.update_xaxes(title_text=None, tickangle=-12)
    figure.update_yaxes(title_text=unit_label, rangemode="tozero")
    figure.update_layout(uniformtext_minsize=9, uniformtext_mode="hide")
    return style_plotly_figure(figure, title=title)


def _render_aggregate_charts(statements: pd.DataFrame) -> None:
    section_heading(
        "AGGREGATE COMPARISONS",
        "Compare only statements with compatible units",
        "No monthly, state-wise, or annual trends are inferred because this source contains no such observations.",
    )
    left, right = st.columns(2, gap="large")
    with left:
        counts = _statement_chart(
            statements,
            ("financial_fraud_complaints", "fir_registered"),
            title="Complaint and FIR statement thresholds",
            unit_label="Source-stated count threshold",
        )
        if counts is None:
            st.info("Complaint and FIR counts are not both available for comparison.")
        else:
            st.plotly_chart(
                counts,
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            st.caption(
                "Complaint submissions and FIR registrations are distinct administrative "
                "process counts; the chart does not imply a conversion rate or one-to-one match."
            )

    with right:
        amounts = _statement_chart(
            statements,
            ("reported_financial_amount", "amount_marked_as_lien"),
            title="Reported amount and amount marked as lien",
            unit_label="INR crore · stated lower bounds",
        )
        if amounts is None:
            st.info("Reported and lien amounts are not both available for comparison.")
        else:
            st.plotly_chart(
                amounts,
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            st.caption(
                "Both are source statements for 2021–2025. Reported amount is not a verified "
                "final loss; lien is not synonymous with recovery or amount saved."
            )

    saved = _statement_chart(
        statements,
        ("financial_amount_saved",),
        title="Amount reported as saved by CFCFRMS",
        unit_label="INR crore · as-of statement",
        colors=(COLORS["cyan"],),
    )
    if saved is not None:
        st.plotly_chart(
            saved,
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
        coverage_row = get_i4c_measure(
            statements,
            "complaints_covered_by_amount_saved_statement",
        )
        if coverage_row is not None:
            coverage, coverage_period = format_i4c_value(coverage_row)
            st.caption(
                f"The associated complaint-coverage statement is {coverage} "
                f"({coverage_period}). It is a separate as-of statement, not an annual trend."
            )
    else:
        st.info("The source does not provide a usable amount-saved value.")


def _render_source_table(statements: pd.DataFrame) -> None:
    section_heading(
        "PROVENANCE",
        "Original statement wording",
        "Keep the source text visible so qualifiers and source-system terminology can be checked.",
    )
    table_rows: list[dict[str, Any]] = []
    for _, row in statements.iterrows():
        display, period = format_i4c_value(row)
        table_rows.append(
            {
                "measure": I4C_MEASURE_LABELS.get(
                    str(row["measure"]),
                    str(row["measure"]),
                ),
                "formatted_statement": display,
                "period": period,
                "source_text": row.get("source_text"),
            }
        )
    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
    )
    source_note(
        "Source: Ministry of Home Affairs / Press Information Bureau release. "
        "I4C/NCRP/CFCFRMS complaint and financial measures are separate from NCRB cases.",
        _OFFICIAL_SOURCE_URL,
    )


def render_financial_fraud() -> None:
    """Render source-qualified I4C aggregate measures without annualization."""
    _header()
    try:
        source_data = load_i4c_data()
        statements = extract_i4c_metrics(source_data)
    except (FileNotFoundError, OSError, TypeError, ValueError, pd.errors.ParserError) as error:
        st.error(f"I4C financial-fraud data could not be loaded: {escape(str(error))}")
        return

    if statements.empty:
        st.info("The I4C source file contains no recognized financial-fraud statements.")
        return

    st.info(
        "Portal complaints, FIRs, reported amounts, lien amounts, and saved amounts have "
        "different definitions. They are displayed as separate statements and are never "
        "added to NCRB registered cybercrime cases."
    )
    _render_metrics(statements)
    _render_aggregate_charts(statements)
    _render_source_table(statements)
