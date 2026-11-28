"""Small reusable layout components for dashboard pages."""

from html import escape
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from src.dashboard.config import COLORS


def metric_card(label: str, value: str, context: str) -> None:
    """Render a compact, responsive metric card with escaped dynamic text."""
    st.markdown(
        (
            '<div class="cy-metric">'
            f'<div class="cy-metric-label">{escape(label)}</div>'
            f'<div class="cy-metric-value">{escape(value)}</div>'
            f'<div class="cy-metric-context">{escape(context)}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def section_heading(eyebrow: str, title: str, description: str = "") -> None:
    """Render a consistent section title and supporting description."""
    st.markdown(
        (
            '<div class="cy-section">'
            f'<div class="cy-eyebrow">{escape(eyebrow)}</div>'
            f"<h2>{escape(title)}</h2>"
            f"<p>{escape(description)}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def page_header(eyebrow: str, title: str, description: str) -> None:
    """Render the shared, accessible hero header used by dashboard pages."""
    st.markdown(
        (
            '<header class="cy-hero" aria-labelledby="cy-page-title">'
            f'<div class="cy-eyebrow">{escape(eyebrow)}</div>'
            f'<h1 id="cy-page-title">{escape(title)}</h1>'
            f"<p>{escape(description)}</p>"
            "</header>"
        ),
        unsafe_allow_html=True,
    )


def source_note(text: str, url: str | None = None) -> None:
    """Show an attribution note with an optional trusted source link."""
    link = f' · <a href="{escape(url, quote=True)}" target="_blank">Official source</a>' if url else ""
    st.markdown(
        f'<div class="cy-source-note">{escape(text)}{link}</div>',
        unsafe_allow_html=True,
    )


def source_card(title: str, description: str) -> None:
    """Render a compact overview card describing one independent data source."""
    st.markdown(
        (
            '<div class="cy-source-card">'
            f"<h3>{escape(title)}</h3>"
            f"<p>{escape(description)}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def format_count(value: Any) -> str:
    """Format a known integer count; missing values remain explicitly unavailable."""
    if value is None:
        return "Unavailable"
    return f"{int(value):,}"


def style_plotly_figure(figure: go.Figure, *, title: str | None = None) -> go.Figure:
    """Apply the shared Plotly dark theme and legible hover/axis styling."""
    figure.update_layout(
        template="plotly_dark",
        title=title,
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font={
            "family": "Segoe UI, Arial, sans-serif",
            "color": COLORS["text"],
            "size": 12,
        },
        margin={"l": 22, "r": 22, "t": 48, "b": 30},
        hoverlabel={
            "bgcolor": COLORS["surface_raised"],
            "bordercolor": COLORS["border"],
            "font": {"color": COLORS["text"], "size": 12},
        },
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": COLORS["muted"]},
        },
    )
    figure.update_xaxes(
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["grid"],
        linecolor=COLORS["border"],
        tickfont={"color": COLORS["muted"]},
        title_font={"color": COLORS["muted"]},
    )
    figure.update_yaxes(
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["grid"],
        linecolor=COLORS["border"],
        tickfont={"color": COLORS["muted"]},
        title_font={"color": COLORS["muted"]},
    )
    return figure
