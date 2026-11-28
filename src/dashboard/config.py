"""Shared dashboard paths, labels, and visual design tokens."""

from pathlib import Path

from src.data_loader import PROJECT_ROOT


DATA_DIR = PROJECT_ROOT / "data"
OFFICIAL_DATA_DIR = DATA_DIR / "official"
REPORT_DIR = PROJECT_ROOT / "reports"
EDA_TABLES_DIR = REPORT_DIR / "eda" / "tables"

NEWS_DATA_PATH = DATA_DIR / "cybercrime-news-sample.csv"
NCRB_STATE_PATH = OFFICIAL_DATA_DIR / "ncrb_state_wise_2020_2024.csv"
NCRB_CRIME_HEAD_PATH = OFFICIAL_DATA_DIR / "ncrb_crime_heads_2020_2024.csv"
I4C_DATA_PATH = OFFICIAL_DATA_DIR / "i4c_financial_fraud_aggregates.csv"
OFFICIAL_SOURCE_METADATA_PATH = OFFICIAL_DATA_DIR / "SOURCE_METADATA.md"
DATA_QUALITY_REPORT_PATH = REPORT_DIR / "data_quality_report.md"

APP_TITLE = "CYBERTRACE INDIA"
APP_SUBTITLE = "Indian Cybercrime Intelligence & Fraud Analytics"

COLORS = {
    "background": "#080f1c",
    "surface": "#0d1726",
    "surface_raised": "#111f31",
    "border": "#1e3046",
    "text": "#e8f0fa",
    "muted": "#91a4ba",
    "blue": "#4b9fff",
    "cyan": "#38d9d2",
    "focus": "#9ccfff",
    "amber": "#f0b45b",
    "red": "#ef7474",
    "grid": "#1c2c40",
}

PAGE_LABELS = {
    "Overview": "Executive overview",
    "Dataset Explorer": "Explore individual project datasets and schemas.",
    "Data Quality": "Review completeness, duplicates, and source-quality limitations.",
    "Crime Analysis": "Explore NCRB-registered case counts and crime-head breakdowns.",
    "Financial Fraud": "Review qualified I4C/NCRP/CFCFRMS aggregate statements.",
    "News Coverage": "Analyze article-volume and metadata coverage, not crime incidence.",
    "Advanced EDA": "Open the project’s independent exploratory-analysis outputs.",
    "Machine Learning": "Review the weak-label tone reproduction experiment and caveats.",
    "Insights & Reports": "Browse source notes, reports, and validation evidence.",
}

I4C_MEASURE_LABELS = {
    "financial_fraud_complaints": "NCRP financial-fraud complaints",
    "reported_financial_amount": "Amount reported",
    "amount_marked_as_lien": "Amount marked as lien",
    "fir_registered": "FIRs registered",
    "complaints_covered_by_amount_saved_statement": "Complaints in saved-amount statement",
    "financial_amount_saved": "Financial amount reported as saved",
}


def project_path(*parts: str) -> Path:
    """Resolve a project-relative path without depending on the launch directory."""
    return PROJECT_ROOT.joinpath(*parts)
