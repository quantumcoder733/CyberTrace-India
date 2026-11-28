"""Source-separated findings, report discovery, and chart export helpers."""

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.data_loader import PROJECT_ROOT
from src.dashboard.config import EDA_TABLES_DIR
from src.dashboard.crime_service import (
    available_crime_years,
    crime_head_distribution,
    detail_total_completeness,
    national_case_series,
    national_year_metrics,
    state_case_change,
    state_case_ranking,
)
from src.dashboard.data_service import load_i4c_data, load_ncrb_data
from src.dashboard.financial_service import (
    extract_i4c_metrics,
    format_i4c_value,
    numeric_i4c_value,
)
from src.dashboard.ml_service import (
    extract_test_metrics,
    load_ml_experiment_artifacts,
    model_comparison_table,
    model_display_name,
    partition_summary,
)
from src.dashboard.news_service import (
    article_time_series,
    geographic_frequency,
    load_processed_news_data,
    news_overview,
    organisation_frequency,
    theme_frequency,
    tone_distribution,
    weekday_frequency,
)
from src.dashboard.quality_service import calculate_dataset_quality


EDA_TABLE_NAMES = frozenset(
    {
        "data_quality_summary.csv",
        "missingness_by_column.csv",
        "outlier_review_flags.csv",
        "processed_news_sample_numeric_summary.csv",
        "processed_news_sample_numeric_association.csv",
        "ncrb_2024_state-ut_measures_spearman_correlation.csv",
        "processed_news_sample_monthly_trend.csv",
        "monthly_monthly_source_series.csv",
        "processed_news_sample_yearly_trend.csv",
    }
)


@dataclass(frozen=True)
class DownloadEntry:
    """A report or image available for read-only download."""

    title: str
    category: str
    relative_path: str
    description: str
    available: bool


REPORT_SPECS = (
    (
        "Data sources and interpretation policy",
        "Project",
        "DATA_SOURCES.md",
        "Source attribution, separation rules, and interpretation boundaries.",
    ),
    (
        "Dataset audit",
        "Project",
        "DATASET_AUDIT.md",
        "Initial project inventory, dataset profile, data quality, and recommendations.",
    ),
    (
        "Official NCRB and I4C source metadata",
        "Source notes",
        "data/official/SOURCE_METADATA.md",
        "Official source provenance, definitions, reporting periods, and validation notes.",
    ),
    (
        "Data quality report",
        "Analysis",
        "reports/data_quality_report.md",
        "Cleaning and validation findings; records are retained and not silently imputed.",
    ),
    (
        "Exploratory data analysis report",
        "Analysis",
        "reports/eda/eda_report.md",
        "Source-separated profiles, descriptive analyses, and EDA table inventory.",
    ),
    (
        "Machine learning readiness report",
        "Machine learning",
        "reports/ml_readiness_report.md",
        "Feasibility boundary and metadata-only weak-label experiment design.",
    ),
    (
        "Model evaluation report",
        "Machine learning",
        "reports/model_evaluation_report.md",
        "Frozen chronological test results and class-wise evaluation.",
    ),
    (
        "Model explainability report",
        "Machine learning",
        "reports/model_explainability_report.md",
        "Saved coefficient and held-out prediction explanations.",
    ),
    (
        "Dashboard foundation report",
        "Dashboard implementation",
        "reports/dashboard_foundation_report.md",
        "Overview page and dashboard foundation implementation record.",
    ),
    (
        "Dashboard analytical pages report",
        "Dashboard implementation",
        "reports/dashboard_analytical_pages_report.md",
        "Dataset Explorer, Data Quality, and Crime Analysis implementation record.",
    ),
    (
        "Dashboard financial and news report",
        "Dashboard implementation",
        "reports/dashboard_financial_news_report.md",
        "Financial Fraud and News Coverage implementation record.",
    ),
    (
        "Dashboard advanced EDA and ML report",
        "Dashboard implementation",
        "reports/dashboard_advanced_eda_ml_report.md",
        "Advanced EDA and Machine Learning implementation record.",
    ),
    (
        "Dashboard Insights & Reports implementation report",
        "Dashboard implementation",
        "reports/dashboard_insights_reports_report.md",
        "Implementation notes for this executive findings and download page.",
    ),
)


METHODOLOGY_STEPS = (
    {
        "title": "Data acquisition",
        "detail": (
            "The official NCRB tables and I4C aggregate statements are attributed to the "
            "Ministry of Home Affairs / PIB release and NCRB Table 9A.1. News coverage is "
            "read from the supplied article-metadata CSV; its collection labels are not "
            "independently verified incidents."
        ),
        "source": "src/acquire_ncrb_data.py · data/official/SOURCE_METADATA.md",
    },
    {
        "title": "Dataset auditing",
        "detail": (
            "Pandas-based inventory and profiling record schemas, types, missingness, "
            "duplicates, date ranges, and value summaries. Each file retains its own "
            "observation unit."
        ),
        "source": "DATASET_AUDIT.md · reports/eda/tables/",
    },
    {
        "title": "Data cleaning",
        "detail": (
            "The article cleaning pipeline standardizes column labels and selected text "
            "tags, keeps the source date beside its parsed form, and derives calendar "
            "fields. It retains every input row and does not impute missing values."
        ),
        "source": "src/data_cleaner.py · reports/data_quality_report.md",
    },
    {
        "title": "Data validation",
        "detail": (
            "Validation checks schemas, duplicate rows and IDs, date parsing, month "
            "consistency, and official NCRB arithmetic. IQR flags are review signals, "
            "not automatic errors or deletion rules."
        ),
        "source": "src/data_validator.py · data/official/SOURCE_METADATA.md",
    },
    {
        "title": "Exploratory Data Analysis",
        "detail": (
            "Univariate, bivariate, multivariate, geographic-label, quality, and "
            "time-series summaries are generated independently by source. Correlation "
            "is descriptive and does not establish causation."
        ),
        "source": "src/eda/ · reports/eda/eda_report.md",
    },
    {
        "title": "Feature engineering",
        "detail": (
            "The bounded experiment vectorizes semicolon-delimited themes, keywords, and "
            "matched terms, adds missingness indicators and calendar features, and excludes "
            "the target and likely leakage fields."
        ),
        "source": "src/features/ · reports/ml_readiness_report.md",
    },
    {
        "title": "Machine learning",
        "detail": (
            "Saved DummyClassifier, Logistic Regression, LinearSVC, and Multinomial Naive "
            "Bayes results are displayed as a source-tone metadata reproduction experiment. "
            "This page does not retrain the saved model."
        ),
        "source": "src/models/ · reports/models/",
    },
    {
        "title": "Model evaluation",
        "detail": (
            "A chronological train/validation/test strategy uses validation macro F1 for "
            "selection. The fixed test set is reported with accuracy, balanced accuracy, "
            "macro/weighted F1, class-wise metrics, and the confusion matrix."
        ),
        "source": "reports/model_evaluation_report.md",
    },
    {
        "title": "Dashboard development",
        "detail": (
            "Streamlit pages reuse cached source-specific services and saved analytical "
            "artifacts. Plotly exports are generated from the same source-aware figures; "
            "original datasets and saved model artifacts remain read-only."
        ),
        "source": "src/dashboard/ · reports/dashboard_*_report.md",
    },
)


def _empty_ncrb_findings() -> dict[str, Any]:
    return {
        "years": [],
        "trend": pd.DataFrame(
            columns=["year", "registered_cases", "year_over_year_change_pct"]
        ),
        "latest_metrics": None,
        "ranking": pd.DataFrame(),
        "state_changes": pd.DataFrame(),
        "crime_heads": pd.DataFrame(),
        "highest_state": None,
        "lowest_state": None,
        "largest_state_increase": None,
        "largest_national_increase": None,
        "largest_crime_head": None,
        "crime_head_reconciles": None,
    }


def calculate_ncrb_findings(
    state_data: pd.DataFrame,
    crime_data: pd.DataFrame,
) -> dict[str, Any]:
    """Calculate descriptive findings from NCRB registered-case tables only."""
    findings = _empty_ncrb_findings()
    years = available_crime_years(state_data)
    if not years or state_data.empty or crime_data.empty:
        return findings

    trend = national_case_series(state_data)
    if trend.empty:
        return findings
    latest_year = int(trend.iloc[-1]["year"])
    ranking = state_case_ranking(state_data, latest_year)
    distribution = crime_head_distribution(crime_data, latest_year)
    changes = (
        state_case_change(state_data, years[0], years[-1])
        if len(years) > 1
        else pd.DataFrame()
    )
    national_changes = trend.assign(
        change_cases=trend["registered_cases"].diff()
    ).dropna(subset=["change_cases"])
    biggest_national_increase = (
        national_changes.sort_values(
            ["change_cases", "year"], ascending=[False, True]
        ).iloc[0].to_dict()
        if not national_changes.empty
        else None
    )
    valid_changes = changes.dropna(subset=["change_cases"])
    biggest_state_increase = (
        valid_changes.sort_values(
            ["change_cases", "state_ut"], ascending=[False, True]
        ).iloc[0].to_dict()
        if not valid_changes.empty
        else None
    )
    valid_heads = distribution.dropna(subset=["registered_cases"])
    largest_head = (
        valid_heads.iloc[0].to_dict() if not valid_heads.empty else None
    )
    highest_state = ranking.iloc[0].to_dict() if not ranking.empty else None
    lowest_state = (
        ranking.sort_values(
            ["registered_cases", "state_ut"], ascending=[True, True]
        ).iloc[0].to_dict()
        if not ranking.empty
        else None
    )

    findings.update(
        {
            "years": years,
            "trend": trend,
            "latest_metrics": national_year_metrics(
                state_data, crime_data, latest_year
            ),
            "ranking": ranking,
            "state_changes": changes,
            "crime_heads": distribution,
            "highest_state": highest_state,
            "lowest_state": lowest_state,
            "largest_state_increase": biggest_state_increase,
            "largest_national_increase": biggest_national_increase,
            "largest_crime_head": largest_head,
            "crime_head_reconciliation": detail_total_completeness(
                state_data, crime_data, latest_year
            ),
        }
    )
    return findings


def calculate_i4c_findings(data: pd.DataFrame) -> dict[str, Any]:
    """Retain each I4C statement's qualifier, unit, period, and source system."""
    statements = extract_i4c_metrics(data)
    cards: list[dict[str, Any]] = []
    for _, row in statements.iterrows():
        display, context = format_i4c_value(row)
        cards.append(
            {
                "measure": str(row.get("measure", "")),
                "display_value": display,
                "context": context,
                "source_text": row.get("source_text"),
            }
        )
    return {"statements": statements, "cards": cards}


def calculate_news_findings(data: pd.DataFrame) -> dict[str, Any]:
    """Summarize article coverage and labels, never treating them as incident counts."""
    if data.empty:
        return {
            "overview": news_overview(data),
            "time_series": article_time_series(data),
            "themes": theme_frequency(data),
            "organisations": organisation_frequency(data),
            "tones": tone_distribution(data),
            "geography": {},
            "weekdays": weekday_frequency(data),
            "top_theme": None,
            "top_organisation": None,
            "top_country_label": None,
            "top_tone": None,
        }

    geographies = {
        field: geographic_frequency(data, field)
        for field in ("country", "continent", "state", "city")
        if field in data.columns
    }
    themes = theme_frequency(data)
    organisations = organisation_frequency(data)
    countries = geographies.get("country", pd.DataFrame())
    tones = tone_distribution(data)
    return {
        "overview": news_overview(data),
        "time_series": article_time_series(data),
        "themes": themes,
        "organisations": organisations,
        "tones": tones,
        "geography": geographies,
        "weekdays": weekday_frequency(data),
        "top_theme": themes.iloc[0].to_dict() if not themes.empty else None,
        "top_organisation": (
            organisations.iloc[0].to_dict() if not organisations.empty else None
        ),
        "top_country_label": (
            countries.iloc[0].to_dict() if not countries.empty else None
        ),
        "top_tone": tones.iloc[0].to_dict() if not tones.empty else None,
    }


def calculate_eda_findings(
    news_data: pd.DataFrame,
    tables: dict[str, pd.DataFrame | None],
) -> dict[str, Any]:
    """Combine live article quality with saved descriptive EDA evidence."""
    if news_data.empty:
        return {"available": False, "quality": None, "evidence": {}}

    quality = calculate_dataset_quality(news_data, "Processed news article metadata")
    saved: dict[str, Any] = {}
    quality_summary = tables.get("data_quality_summary.csv")
    if quality_summary is not None and not quality_summary.empty:
        row = quality_summary.loc[
            quality_summary["dataset"].eq("data/processed/cybercrime_cleaned.csv")
        ]
        if not row.empty:
            saved["quality_summary"] = row.iloc[0].to_dict()

    missingness = tables.get("missingness_by_column.csv")
    if missingness is not None and not missingness.empty:
        article_missingness = missingness.loc[
            missingness["dataset"].eq("data/processed/cybercrime_cleaned.csv")
        ]
        saved["missingness"] = article_missingness.sort_values(
            "missing_pct", ascending=False
        ).head(5)

    outliers = tables.get("outlier_review_flags.csv")
    if outliers is not None and not outliers.empty:
        saved["priority_outlier_review"] = outliers.loc[
            outliers["dataset"].eq("data/processed/cybercrime_cleaned.csv")
            & outliers["column"].eq("priority")
        ]

    priority = tables.get("processed_news_sample_numeric_summary.csv")
    if priority is not None and not priority.empty:
        saved["priority_summary"] = priority.loc[
            priority["column"].eq("priority")
        ]
    association = tables.get("processed_news_sample_numeric_association.csv")
    if association is not None and not association.empty:
        saved["priority_year_association"] = association.copy()

    ncrb_association = tables.get(
        "ncrb_2024_state-ut_measures_spearman_correlation.csv"
    )
    if ncrb_association is not None and not ncrb_association.empty:
        saved["ncrb_association"] = ncrb_association.copy()

    support_monthly = tables.get("monthly_monthly_source_series.csv")
    sample_monthly = tables.get("processed_news_sample_monthly_trend.csv")
    if (
        support_monthly is not None
        and sample_monthly is not None
        and {"month", "articles"}.issubset(support_monthly.columns)
        and {"month", "unique_articles"}.issubset(sample_monthly.columns)
    ):
        support = support_monthly.copy()
        sample = sample_monthly.copy()
        support["month_key"] = pd.to_datetime(
            support["month"], format="mixed", errors="coerce"
        ).dt.strftime("%Y-%m")
        sample["month_key"] = pd.to_datetime(
            sample["month"], format="mixed", errors="coerce"
        ).dt.strftime("%Y-%m")
        joined = support.merge(
            sample,
            on="month_key",
            how="inner",
            suffixes=("_support", "_sample"),
        ).dropna(subset=["month_key"])
        if not joined.empty:
            saved["supporting_monthly_comparison"] = {
                "months_compared": int(len(joined)),
                "exact_monthly_count_matches": int(
                    pd.to_numeric(joined["articles"], errors="coerce")
                    .eq(pd.to_numeric(joined["unique_articles"], errors="coerce"))
                    .sum()
                ),
                "supporting_aggregate_total": int(
                    pd.to_numeric(support["articles"], errors="coerce").sum()
                ),
                "sample_article_total": int(
                    pd.to_numeric(sample["unique_articles"], errors="coerce").sum()
                ),
            }

    return {"available": True, "quality": quality, "evidence": saved}


def calculate_ml_findings(artifacts: dict[str, Any] | None) -> dict[str, Any]:
    """Extract saved experiment results without fitting or altering the model."""
    empty = {
        "available": False,
        "selected_model": None,
        "comparison": pd.DataFrame(),
        "metrics": None,
        "partitions": pd.DataFrame(),
        "feature_count": None,
        "neutral_metrics": None,
        "coefficients": pd.DataFrame(),
    }
    if not artifacts:
        return empty
    metrics = extract_test_metrics(artifacts["test_metrics"])
    metadata = artifacts.get("selected_metadata", {})
    feature_metadata = artifacts.get("feature_metadata", {})
    feature_shape = feature_metadata.get("matrix_shape", [])
    feature_count = feature_shape[1] if len(feature_shape) > 1 else None
    selected = metrics["selected"]
    neutral = selected.get("per_class", {}).get("neutral")
    comparison = model_comparison_table(artifacts.get("comparison", pd.DataFrame()))
    return {
        "available": True,
        "selected_model": model_display_name(
            str(metadata.get("selected_algorithm", "Unavailable"))
        ),
        "comparison": comparison,
        "metrics": metrics,
        "partitions": partition_summary(artifacts.get("manifest", pd.DataFrame())),
        "feature_count": feature_count,
        "neutral_metrics": neutral,
        "coefficients": artifacts.get("coefficient_rankings", pd.DataFrame()),
    }


@st.cache_data(show_spinner=False)
def load_eda_table(name: str) -> pd.DataFrame | None:
    """Read an allow-listed generated EDA table; return None if it is unavailable."""
    if name not in EDA_TABLE_NAMES:
        raise ValueError(f"Unknown EDA evidence table: {name}")
    path = EDA_TABLES_DIR / name
    if not path.is_file():
        return None
    return pd.read_csv(path, low_memory=False)


def load_insight_sources() -> dict[str, Any]:
    """Load each source independently so one unavailable dataset does not hide others."""
    sources: dict[str, Any] = {"data": {}, "errors": {}, "eda_tables": {}}
    loaders: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("ncrb", load_ncrb_data),
        ("i4c", load_i4c_data),
        ("news", load_processed_news_data),
        ("ml", load_ml_experiment_artifacts),
    )
    for key, loader in loaders:
        try:
            sources["data"][key] = loader()
        except (
            FileNotFoundError,
            OSError,
            UnicodeError,
            ValueError,
            TypeError,
            KeyError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as error:
            sources["errors"][key] = str(error)

    for name in EDA_TABLE_NAMES:
        try:
            table = load_eda_table(name)
        except (
            OSError,
            UnicodeError,
            ValueError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as error:
            sources["errors"][f"eda:{name}"] = str(error)
        else:
            sources["eda_tables"][name] = table
    return sources


def discover_reports(project_root: str | Path = PROJECT_ROOT) -> tuple[DownloadEntry, ...]:
    """List requested reports, including missing files with explicit availability."""
    root = Path(project_root).resolve()
    entries = []
    for title, category, relative_path, description in REPORT_SPECS:
        path = (root / relative_path).resolve()
        entries.append(
            DownloadEntry(
                title=title,
                category=category,
                relative_path=relative_path,
                description=description,
                available=path.is_relative_to(root) and path.is_file(),
            )
        )
    return tuple(entries)


def discover_visualizations(project_root: str | Path = PROJECT_ROOT) -> tuple[DownloadEntry, ...]:
    """Inventory existing PNG charts without relabeling unsupported legacy figures."""
    root = Path(project_root).resolve()
    entries: list[DownloadEntry] = []
    for folder in ("figures/eda", "visualizations/models", "figures"):
        directory = root / folder
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.png"), key=lambda item: item.name.casefold()):
            relative = path.relative_to(root).as_posix()
            if folder == "visualizations/models":
                category = "Machine learning"
                description = "Existing saved model or evaluation visualization."
            elif folder == "figures":
                category = "Legacy figure"
                description = (
                    "Original project figure; its population and measurement definition "
                    "are not used as evidence in this page's calculated findings."
                )
            elif path.name.startswith("ncrb_"):
                category = "NCRB analysis"
                description = "Existing chart of official NCRB registered-case data."
            elif path.name.startswith("processed_news_sample_"):
                category = "News coverage"
                description = "Existing chart of primary news article metadata coverage."
            else:
                category = "Supporting aggregate EDA"
                description = (
                    "Existing EDA chart for a supporting aggregate; not combined with "
                    "NCRB, I4C, or primary news sample counts."
                )
            entries.append(
                DownloadEntry(
                    title=path.stem.replace("_", " ").title(),
                    category=category,
                    relative_path=relative,
                    description=description,
                    available=True,
                )
            )
    return tuple(entries)


def read_project_asset(
    relative_path: str,
    project_root: str | Path = PROJECT_ROOT,
) -> bytes:
    """Read one existing project download while rejecting paths outside its root."""
    root = Path(project_root).resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Download path must remain inside the project directory.")
    if not path.is_file():
        raise FileNotFoundError(f"Download is unavailable: {relative_path}")
    return path.read_bytes()


def chart_export_availability(
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Report interactive and static export support separately."""
    return {
        "html": True,
        "plotly_png_renderer": find_spec("kaleido") is not None,
        "existing_png_count": sum(
            entry.available for entry in discover_visualizations(project_root)
        ),
    }


def figure_to_html_bytes(figure: go.Figure) -> bytes:
    """Export a displayed Plotly figure as a self-contained HTML download."""
    return pio.to_html(
        figure,
        full_html=True,
        include_plotlyjs="cdn",
        config={"displaylogo": False, "responsive": True},
    ).encode("utf-8")


def i4c_chart_values(data: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Expose chartable I4C values in their own statement groups, without summing."""
    if data.empty or "measure" not in data.columns:
        return {
            measure: {"value": None, "formatted": "Unavailable"}
            for measure in (
                "financial_fraud_complaints",
                "reported_financial_amount",
                "amount_marked_as_lien",
                "fir_registered",
                "complaints_covered_by_amount_saved_statement",
                "financial_amount_saved",
            )
        }
    return {
        measure: {
            "value": numeric_i4c_value(data, measure),
            "formatted": format_i4c_value(
                data.loc[data["measure"].eq(measure)].iloc[0]
                if "measure" in data.columns
                and data["measure"].eq(measure).any()
                else None
            )[0],
        }
        for measure in (
            "financial_fraud_complaints",
            "reported_financial_amount",
            "amount_marked_as_lien",
            "fir_registered",
            "complaints_covered_by_amount_saved_statement",
            "financial_amount_saved",
        )
    }

