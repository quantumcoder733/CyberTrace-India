"""CYBERTRACE INDIA Streamlit dashboard entry point."""

import streamlit as st

from src.dashboard.config import APP_TITLE, PAGE_LABELS
from src.dashboard.components import section_heading
from src.dashboard.navigation import render_navigation
from src.dashboard.pages.crime_analysis import render_crime_analysis
from src.dashboard.pages.data_quality import render_data_quality
from src.dashboard.pages.dataset_explorer import render_dataset_explorer
from src.dashboard.pages.advanced_eda import render_advanced_eda
from src.dashboard.pages.financial_fraud import render_financial_fraud
from src.dashboard.pages.insights_reports import render_insights_reports
from src.dashboard.pages.machine_learning import render_machine_learning
from src.dashboard.pages.news_coverage import render_news_coverage
from src.dashboard.pages.overview import render_overview
from src.dashboard.styles import inject_global_styles


def _render_staged_page(page_name: str) -> None:
    """Make planned navigation destinations explicit without implying they are built."""
    section_heading("DASHBOARD MODULE", page_name, PAGE_LABELS[page_name])
    st.info(
        "This page is reserved for a later dashboard phase. The current foundation "
        "implements the Overview, Dataset Explorer, Data Quality, Crime Analysis, "
        "Financial Fraud, News Coverage, Advanced EDA, and Machine Learning pages."
    )
    st.caption(
        "No placeholder metrics or sample charts are shown. Use Overview for the "
        "source-verified overview or an implemented analytical page for source-aware "
        "dataset, crime, financial-fraud, news-coverage, EDA, and model-experiment analysis."
    )


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()
active_page = render_navigation()

if active_page == "Overview":
    render_overview()
elif active_page == "Dataset Explorer":
    render_dataset_explorer()
elif active_page == "Data Quality":
    render_data_quality()
elif active_page == "Crime Analysis":
    render_crime_analysis()
elif active_page == "Financial Fraud":
    render_financial_fraud()
elif active_page == "News Coverage":
    render_news_coverage()
elif active_page == "Advanced EDA":
    render_advanced_eda()
elif active_page == "Machine Learning":
    render_machine_learning()
elif active_page == "Insights & Reports":
    render_insights_reports()
else:
    _render_staged_page(active_page)
