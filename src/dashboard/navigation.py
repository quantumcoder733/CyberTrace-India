"""Sidebar navigation for the staged multi-page dashboard."""

from dataclasses import dataclass

import streamlit as st

from src.dashboard.config import APP_TITLE, APP_SUBTITLE, PAGE_LABELS


@dataclass(frozen=True)
class NavigationItem:
    name: str
    icon: str


NAVIGATION_ITEMS = (
    NavigationItem("Overview", "◈"),
    NavigationItem("Dataset Explorer", "▤"),
    NavigationItem("Data Quality", "◉"),
    NavigationItem("Crime Analysis", "⌁"),
    NavigationItem("Financial Fraud", "◇"),
    NavigationItem("News Coverage", "▧"),
    NavigationItem("Advanced EDA", "⌘"),
    NavigationItem("Machine Learning", "∿"),
    NavigationItem("Insights & Reports", "▱"),
)


def render_navigation() -> str:
    """Show the sidebar brand and page list, returning the selected page."""
    st.sidebar.markdown(
        (
            '<div class="cy-brand">'
            '<div class="cy-brand-mark">INDIA · CYBER INTELLIGENCE</div>'
            f'<div class="cy-brand-title">{APP_TITLE}</div>'
            f'<div class="cy-brand-subtitle">{APP_SUBTITLE}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    labels = {item.name: f"{item.icon}   {item.name}" for item in NAVIGATION_ITEMS}
    selected = st.sidebar.radio(
        "Navigation",
        options=[item.name for item in NAVIGATION_ITEMS],
        format_func=lambda name: labels[name],
        label_visibility="collapsed",
        key="cybertrace_active_page",
    )
    st.sidebar.markdown(
        (
            '<div class="cy-sidebar-foot">'
            f"<strong>{selected}</strong><br>"
            f"{PAGE_LABELS[selected]}<br><br>"
            "NCRB cases · I4C statements · News-coverage metadata<br>"
            "Separate sources and counting units"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    return selected
