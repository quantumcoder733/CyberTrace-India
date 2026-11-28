"""Read-only data-quality monitoring across catalogued project CSV datasets."""

from html import escape
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.components import (
    metric_card,
    page_header,
    section_heading,
    source_note,
    style_plotly_figure,
)
from src.dashboard.config import COLORS
from src.dashboard.dataset_catalog import DatasetRecord, discover_csv_datasets, load_csv_dataset
from src.dashboard.data_service import load_ncrb_data
from src.eda.ncrb_analysis import validate_ncrb_tables
from src.dashboard.quality_service import (
    get_dataset_quality,
    load_eda_quality_summary,
    load_quality_report_findings,
    quality_comparison_row,
)


DEFAULT_COMPARISON_PATHS = (
    "data/cybercrime-news-sample.csv",
    "data/processed/cybercrime_cleaned.csv",
    "data/official/ncrb_state_wise_2020_2024.csv",
    "data/official/ncrb_crime_heads_2020_2024.csv",
    "data/official/i4c_financial_fraud_aggregates.csv",
)


def _header() -> None:
    page_header(
        "DATA GOVERNANCE · READ-ONLY MONITOR",
        "Data Quality",
        "Review completeness, duplicates, date consistency, and validation flags "
        "without changing source records. A check that does not apply is shown as "
        "not applicable—not as zero.",
    )


def _metric_row(metrics: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(metrics), gap="medium")
    for column, (label, value, context) in zip(columns, metrics):
        with column:
            metric_card(label, value, context)


def _render_missingness(quality: dict[str, Any]) -> None:
    missingness = quality["missingness"].sort_values(
        ["missing_count", "column"],
        ascending=[False, True],
    )
    section_heading(
        "COMPLETENESS",
        "Missing values by column",
        "Missing cells are reported as observed; no values are filled or recoded.",
    )
    left, right = st.columns((1.05, 0.95), gap="large")
    with left:
        nonzero = missingness.loc[missingness["missing_count"].gt(0)]
        if nonzero.empty:
            st.info("No missing cells were detected in this dataset.")
        else:
            figure = px.bar(
                nonzero.sort_values("missing_count"),
                x="missing_count",
                y="column",
                orientation="h",
                color="missing_pct",
                color_continuous_scale=[[0, "#1c537c"], [1, COLORS["cyan"]]],
                hover_data={"missing_pct": ":.2f", "missing_count": ":,d"},
                labels={
                    "missing_count": "Missing cells",
                    "column": "Column",
                    "missing_pct": "Missing (%)",
                },
            )
            st.plotly_chart(
                style_plotly_figure(figure, title="Missing values by column"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
    with right:
        st.markdown("**Missingness summary**")
        st.dataframe(
            missingness.rename(
                columns={
                    "column": "column",
                    "missing_count": "missing_count",
                    "missing_pct": "missing_pct",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def _render_validation_findings(
    relative_path: str,
    data: pd.DataFrame,
    quality: dict[str, Any],
) -> None:
    section_heading(
        "VALIDATION SIGNALS",
        "Dates, categories, and review flags",
        "Flags identify records for inspection; they do not prove an observation is wrong.",
    )
    date_column = quality["date_column"]
    mismatch_available = date_column is not None and "month" in data.columns
    invalid_month_available = date_column is None and "month" in data.columns
    date_value = (
        f"{quality['invalid_nonempty_dates']:,}"
        if date_column is not None
        else "Not applicable"
    )
    month_value = (
        f"{quality['date_month_mismatch_rows']:,}"
        if mismatch_available
        else "Not applicable"
    )
    if invalid_month_available:
        month_value = f"{quality['invalid_nonempty_months']:,} invalid month labels"
    outlier_value = (
        f"{sum(int(item['flagged_count']) for item in quality['outliers']):,}"
        if quality["outliers"]
        else "Not applicable"
    )
    outlier_context = (
        f"Across {len(quality['outliers']):,} numeric columns; review-only"
        if quality["outliers"]
        else "No numeric columns met the analyzer's minimum observations"
    )
    _metric_row(
        [
            (
                "Invalid non-empty dates",
                date_value,
                f"Checked using `{date_column}`" if date_column else "No date column",
            ),
            (
                "Date/month mismatches",
                month_value,
                "Compared only where both date and month columns exist",
            ),
            (
                "Duplicate article IDs",
                (
                    f"{quality['duplicate_id_rows_keep_all']:,}"
                    if "article_id" in data.columns
                    else "Not applicable"
                ),
                "Rows participating in repeated IDs",
            ),
            (
                "IQR review flags",
                outlier_value,
                outlier_context,
            ),
        ]
    )

    formatting = quality["categorical_formatting"]
    flagged_formatting = formatting.loc[
        formatting[
            [
                "outer_whitespace_rows",
                "repeated_internal_whitespace_rows",
                "case_variant_groups",
            ]
        ].gt(0).any(axis=1)
    ] if not formatting.empty else formatting
    if flagged_formatting.empty:
        st.info("No categorical whitespace or case-variant flags were found.")
    else:
        st.markdown("**Categorical formatting flags (not automatically corrected)**")
        st.dataframe(flagged_formatting, width="stretch", hide_index=True)

    if quality["outliers"]:
        st.markdown("**Numerical review flags**")
        st.dataframe(
            pd.DataFrame(quality["outliers"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No numerical columns met the EDA outlier check's minimum data requirement.")

    quality_summary = load_eda_quality_summary()
    if quality_summary is not None:
        historical = quality_summary.loc[quality_summary["dataset"].eq(relative_path)]
        if not historical.empty:
            with st.expander("Existing EDA quality profile for this source"):
                st.dataframe(historical, width="stretch", hide_index=True)
    elif relative_path.startswith("data/"):
        st.info("The archived EDA quality-summary CSV is unavailable.")


def _render_existing_report() -> None:
    findings = load_quality_report_findings()
    with st.expander("Existing cleaning and validation report", expanded=False):
        if findings is None:
            st.info("The existing data-quality report is unavailable.")
            return
        st.caption(
            "Selected historical findings for the original news sample; the full report "
            "documents cleaning decisions and source limitations."
        )
        for finding in findings:
            st.markdown(f"- {finding}")


def _render_ncrb_reconciliation(selected_path: str) -> None:
    if not selected_path.startswith("data/official/ncrb_"):
        return
    try:
        state_data, crime_data = load_ncrb_data()
        validation = validate_ncrb_tables(state_data, crime_data)
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Official NCRB reconciliation could not be verified: {escape(str(error))}")
        return
    if validation["all_checks_passed"]:
        st.success(
            "Official NCRB State/UT and crime-head totals reconcile across the published "
            "2020–2024 years. This checks transcription/arithmetic, not the underlying "
            "administrative reporting process."
        )
        with st.expander("NCRB reconciliation checks"):
            st.dataframe(validation["checks"], width="stretch", hide_index=True)


def _render_comparison(
    records: tuple[DatasetRecord, ...],
    current_path: str,
) -> None:
    section_heading(
        "CROSS-DATASET MONITOR",
        "Compare compatible quality indicators",
        "Each CSV is assessed independently; percentages use that file's own row/cell denominator.",
    )
    available = {record.relative_path: record for record in records}
    defaults = [
        path for path in DEFAULT_COMPARISON_PATHS if path in available
    ]
    if current_path not in defaults and current_path in available:
        defaults.append(current_path)
    selected_paths = st.multiselect(
        "Datasets to compare",
        options=list(available),
        default=defaults,
        format_func=lambda path: f"{path} · {available[path].category}",
        key="quality_comparison_datasets",
    )
    if not selected_paths:
        st.info("Select one or more datasets to build a quality comparison.")
        return

    rows = []
    for path in selected_paths:
        try:
            profile = get_dataset_quality(path)
        except (FileNotFoundError, OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
            rows.append(
                {
                    "dataset": path,
                    "category": available[path].category,
                    "load_status": f"Unavailable: {error}",
                }
            )
        else:
            rows.append(quality_comparison_row(path, available[path].category, profile))
    comparison = pd.DataFrame(rows)
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption(
        "Duplicate percentage counts rows participating in an exact-duplicate group. "
        "Date and month checks that do not apply appear blank (N/A), not as zero."
    )


def render_data_quality() -> None:
    """Render a read-only quality monitor for source and analytical CSV datasets."""
    _header()
    try:
        records = discover_csv_datasets()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not discover project CSV datasets: {escape(str(error))}")
        return
    if not records:
        st.info("No CSV datasets are available to profile.")
        return
    paths = [record.relative_path for record in records]
    default_path = (
        "data/official/ncrb_state_wise_2020_2024.csv"
        if "data/official/ncrb_state_wise_2020_2024.csv" in paths
        else paths[0]
    )
    selected_path = st.selectbox(
        "Dataset to inspect",
        options=paths,
        index=paths.index(default_path),
        format_func=lambda path: f"{path} · {next(record.category for record in records if record.relative_path == path)}",
        key="quality_selected_dataset",
    )
    try:
        data = load_csv_dataset(selected_path)
        quality = get_dataset_quality(selected_path)
    except (FileNotFoundError, OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Quality profile unavailable: {escape(str(error))}")
        return

    rows = int(quality["rows"])
    columns = int(quality["columns"])
    cell_count = rows * columns
    missing_cells = int(quality["missing_cells"])
    missing_pct = f"{missing_cells / cell_count * 100:.2f}%" if cell_count else "N/A"
    duplicates = int(quality["exact_duplicate_rows_keep_all"])
    duplicate_pct = f"{duplicates / rows * 100:.2f}%" if rows else "N/A"
    _metric_row(
        [
            ("Rows", f"{rows:,}", selected_path),
            ("Columns", f"{columns:,}", "Source schema"),
            ("Missing cells", f"{missing_cells:,}", f"{missing_pct} of all cells"),
            (
                "Exact duplicate rows",
                f"{duplicates:,}",
                f"{quality['exact_duplicate_rows_beyond_first']:,} rows beyond first · {duplicate_pct}",
            ),
        ]
    )
    source_note(
        f"Source: {selected_path}. Exact duplicates are reported with `keep=False` "
        "(all rows participating); duplicate records remain intact. NCRB registered "
        "cases are official reported cases, not the complete prevalence of cybercrime."
    )
    dtype_counts = data.dtypes.astype(str).value_counts().rename_axis("data_type").rename(
        "columns"
    ).reset_index()
    with st.expander("Column data-type overview", expanded=False):
        st.dataframe(dtype_counts, width="stretch", hide_index=True)

    _render_missingness(quality)
    _render_validation_findings(selected_path, data, quality)
    _render_ncrb_reconciliation(selected_path)
    _render_existing_report()
    _render_comparison(records, selected_path)
