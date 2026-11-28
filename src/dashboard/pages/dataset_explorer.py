"""Dataset catalogue, profile, and paginated source-preserving preview."""

import math
from html import escape
from pathlib import Path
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
from src.dashboard.dataset_catalog import (
    DATASET_CATEGORIES,
    DatasetRecord,
    apply_dataset_filters,
    categorical_distribution,
    discover_csv_datasets,
    discover_non_csv_data_artifacts,
    load_csv_dataset,
    numerical_summary,
    profile_dataset,
)


def _format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if amount < 1024 or unit == "GB":
            return f"{amount:,.1f} {unit}"
        amount /= 1024
    return f"{amount:,.1f} GB"


def _page_header() -> None:
    page_header(
        "DATA WORKSPACE · CSV CATALOGUE",
        "Dataset Explorer",
        "Inspect each project dataset independently: schema, completeness, "
        "descriptive statistics, and a searchable, filterable preview. Source files "
        "are read-only and are never cleaned or overwritten here.",
    )


def _format_dataset_option(record: DatasetRecord) -> str:
    dimensions = (
        f"{record.rows:,} × {record.columns}"
        if record.rows is not None and record.columns is not None
        else "unavailable"
    )
    return f"{Path(record.relative_path).name} · {record.category} · {dimensions}"


def _filter_controls(data: pd.DataFrame) -> pd.DataFrame:
    search_col, column_col = st.columns((1.1, 0.9), gap="medium")
    with search_col:
        search_text = st.text_input(
            "Search all columns",
            placeholder="Search text, category, year, or source value",
            key="dataset_explorer_search",
        )
    with column_col:
        filter_options = ["No column filter", *[str(column) for column in data.columns]]
        selected_filter = st.selectbox(
            "Filter one column",
            options=filter_options,
            key="dataset_explorer_filter_column",
        )

    filter_column = (
        None if selected_filter == "No column filter" else selected_filter
    )
    selected_values: list[Any] = []
    numeric_bounds: tuple[float, float] | None = None
    date_bounds: tuple[pd.Timestamp, pd.Timestamp] | None = None
    column_search = ""

    if filter_column:
        series = data[filter_column]
        is_temporal = (
            pd.api.types.is_datetime64_any_dtype(series.dtype)
            or filter_column.casefold() in {"date", "date_raw", "month", "as_of_date"}
        )
        if is_temporal:
            parsed = pd.to_datetime(series, format="mixed", errors="coerce").dropna()
            if parsed.empty:
                st.info(f"No parseable dates are available in `{filter_column}`.")
            else:
                first, last = parsed.min().date(), parsed.max().date()
                selected_dates = st.date_input(
                    f"Date range · {filter_column}",
                    value=(first, last),
                    min_value=first,
                    max_value=last,
                    key="dataset_explorer_date_range",
                )
                if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
                    date_bounds = (
                        pd.Timestamp(selected_dates[0]),
                        pd.Timestamp(selected_dates[1]) + pd.Timedelta(days=1)
                        - pd.Timedelta(nanoseconds=1),
                    )
        elif pd.api.types.is_numeric_dtype(series.dtype):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                minimum = float(numeric.min())
                maximum = float(numeric.max())
                if minimum == maximum:
                    st.caption(f"All available values are {minimum:g}.")
                    numeric_bounds = (minimum, maximum)
                elif pd.api.types.is_integer_dtype(series.dtype):
                    numeric_bounds = st.slider(
                        f"Value range · {filter_column}",
                        min_value=int(minimum),
                        max_value=int(maximum),
                        value=(int(minimum), int(maximum)),
                        key="dataset_explorer_numeric_range",
                    )
                else:
                    numeric_bounds = st.slider(
                        f"Value range · {filter_column}",
                        min_value=minimum,
                        max_value=maximum,
                        value=(minimum, maximum),
                        key="dataset_explorer_numeric_range",
                    )
        else:
            values = series.dropna().unique().tolist()
            if len(values) <= 250:
                ordered_values = sorted(values, key=lambda value: str(value).casefold())
                selected_values = st.multiselect(
                    f"Choose `{filter_column}` values",
                    options=ordered_values,
                    key="dataset_explorer_categorical_values",
                )
                st.caption("Leave empty to include every value.")
            else:
                column_search = st.text_input(
                    f"Search within `{filter_column}`",
                    placeholder="Literal, case-insensitive substring",
                    key="dataset_explorer_column_search",
                )

    return apply_dataset_filters(
        data,
        search_text=search_text,
        filter_column=filter_column,
        selected_values=selected_values,
        numeric_bounds=numeric_bounds,
        date_bounds=date_bounds,
        column_search=column_search,
    )


def _render_preview(relative_path: str, filtered: pd.DataFrame) -> None:
    section_heading(
        "INTERACTIVE DATA PREVIEW",
        "Search, filter, and inspect records",
        "Search spans all columns. The optional column filter is generated from this dataset's schema.",
    )
    if filtered.empty:
        st.info("No records match the current search and filter settings.")
        return

    left, right, columns_col = st.columns((0.7, 0.7, 1.6), gap="medium")
    with left:
        page_size = st.selectbox(
            "Rows per page",
            options=(10, 25, 50, 100),
            index=1,
            key="dataset_explorer_page_size",
        )
    page_count = max(1, math.ceil(len(filtered) / page_size))
    with right:
        page_key = f"dataset_explorer_page_{relative_path}"
        if page_key in st.session_state:
            st.session_state[page_key] = min(
                max(int(st.session_state[page_key]), 1),
                page_count,
            )
        page_number = st.number_input(
            "Page",
            min_value=1,
            max_value=page_count,
            value=1,
            step=1,
            key=page_key,
        )
    with columns_col:
        visible_columns = st.multiselect(
            "Preview columns",
            options=[str(column) for column in filtered.columns],
            default=[str(column) for column in filtered.columns],
            key=f"dataset_explorer_columns_{relative_path}",
        )
    if not visible_columns:
        st.info("Select at least one column to render the preview table.")
        return
    start = (int(page_number) - 1) * page_size
    page = filtered.iloc[start : start + page_size]
    st.dataframe(
        page.loc[:, visible_columns],
        width="stretch",
        height=440,
        hide_index=True,
    )
    st.caption(
        f"Showing {start + 1:,}–{min(start + len(page), len(filtered)):,} "
        f"of {len(filtered):,} filtered rows · page {page_number:,} of {page_count:,}."
    )
    st.download_button(
        "Download filtered dataset as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(relative_path).stem}_filtered.csv",
        mime="text/csv",
        key=f"dataset_explorer_download_{relative_path}",
    )


def render_dataset_explorer() -> None:
    """Render the complete read-only dataset exploration experience."""
    _page_header()
    try:
        records = discover_csv_datasets()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not discover project CSV datasets: {escape(str(error))}")
        return
    if not records:
        st.info("No CSV datasets were found in the project data or EDA output folders.")
        return

    category_col, count_col = st.columns((1, 2), gap="medium")
    with category_col:
        selected_category = st.selectbox(
            "Catalogue category",
            options=("All categories", *DATASET_CATEGORIES),
            key="dataset_explorer_category",
        )
    category_records = [
        record
        for record in records
        if selected_category == "All categories" or record.category == selected_category
    ]
    with count_col:
        st.caption(
            f"{len(category_records):,} tabular datasets shown · "
            f"{len(records):,} CSV files discovered across `data/` and `reports/eda/tables/`."
        )
    catalog = pd.DataFrame(
        [
            {
                "dataset": record.relative_path,
                "category": record.category,
                "rows": record.rows,
                "columns": record.columns,
                "source": record.source,
                "load_status": record.error or "available",
            }
            for record in category_records
        ]
    )
    with st.expander("Browse the complete dataset catalogue", expanded=False):
        st.dataframe(catalog, width="stretch", hide_index=True, height=300)
    with st.expander("Other data artifacts (not tabular CSV datasets)", expanded=False):
        artifacts = discover_non_csv_data_artifacts()
        if artifacts.empty:
            st.caption("No JSON, NPZ, or PDF data artifacts were found under data/.")
        else:
            st.dataframe(artifacts, width="stretch", hide_index=True)

    options = [record.relative_path for record in category_records]
    if not options:
        st.info("No CSV datasets belong to this category.")
        return
    selected_path = st.selectbox(
        "Select a dataset",
        options=options,
        format_func=lambda path: _format_dataset_option(
            next(record for record in category_records if record.relative_path == path)
        ),
        key="dataset_explorer_selected_path",
    )
    selected_record = next(
        record for record in category_records if record.relative_path == selected_path
    )
    if selected_record.error:
        st.error(f"Dataset metadata could not be read: {selected_record.error}")
        return

    try:
        data = load_csv_dataset(selected_path)
        overview = profile_dataset(data, selected_path)
    except (FileNotFoundError, OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Dataset could not be loaded: {escape(str(error))}")
        return

    source_note(
        f"Category: {selected_record.category}. Source file: {selected_path}. "
        "Rows retain their source values; no cleaning or imputation is applied."
    )
    _render_metrics(data, overview)
    _render_schema(data, overview)
    filtered = _filter_controls(data)
    _render_preview(selected_path, filtered)
    _render_statistics(filtered, overview, selected_path)


def _render_metrics(data: pd.DataFrame, overview: dict[str, Any]) -> None:
    columns = st.columns(4, gap="medium")
    metrics = (
        ("Rows", f"{len(data):,}", "Current dataset"),
        ("Columns", f"{len(data.columns):,}", "Source schema"),
        ("Missing cells", f"{int(data.isna().sum().sum()):,}", "Not imputed"),
        ("Memory", _format_bytes(int(overview["memory_usage_bytes"])), "In-memory estimate"),
    )
    for column, (label, value, context) in zip(columns, metrics):
        with column:
            metric_card(label, value, context)


def _render_schema(data: pd.DataFrame, overview: dict[str, Any]) -> None:
    section_heading(
        "DATASET PROFILE",
        "Schema, completeness, and cardinality",
        "Unique counts exclude missing values; memory is a DataFrame estimate, not CSV file size.",
    )
    profiles = pd.DataFrame(overview["columns_profile"])
    profiles = profiles.rename(
        columns={
            "column": "column",
            "dtype": "data_type",
            "unique_non_missing": "unique_values",
            "missing_count": "missing_values",
            "missing_pct": "missing_pct",
            "measurement_scale": "measurement_scale",
            "high_cardinality": "high_cardinality",
        }
    )
    date_column = next(
        (
            name
            for name in ("date_raw", "date", "month", "as_of_date")
            if name in profiles["column"].tolist()
        ),
        None,
    )
    dtype_summary = data.dtypes.astype(str).value_counts()
    st.caption(
        "Data types: "
        + " · ".join(f"`{dtype}`: {count}" for dtype, count in dtype_summary.items())
    )
    if date_column:
        raw_dates = data[date_column]
        parsed_dates = pd.to_datetime(raw_dates, format="mixed", errors="coerce")
        valid_dates = parsed_dates.dropna()
        if valid_dates.empty:
            st.caption(f"Date-like field `{date_column}` has no parseable values.")
        else:
            nonempty = raw_dates.notna() & raw_dates.astype("string").str.strip().ne("")
            invalid_count = int((nonempty & parsed_dates.isna()).sum())
            st.caption(
                f"Date range in `{date_column}`: {valid_dates.min():%Y-%m-%d} to "
                f"{valid_dates.max():%Y-%m-%d} · {invalid_count:,} invalid non-empty values."
            )
    st.dataframe(profiles, width="stretch", hide_index=True, height=360)


def _render_statistics(
    filtered: pd.DataFrame,
    overview: dict[str, Any],
    dataset_name: str,
) -> None:
    section_heading(
        "DESCRIPTIVE STATISTICS",
        "Summaries for the filtered dataset",
        "Statistics are descriptive only. They do not imply causal or source-level comparability.",
    )
    numeric_col, category_col = st.columns((1.15, 0.85), gap="large")
    with numeric_col:
        numeric = numerical_summary(filtered, dataset_name)
        st.markdown("**Numerical columns**")
        if numeric.empty:
            st.info("No numeric columns with observed values are available in this selection.")
        else:
            st.dataframe(numeric.drop(columns="dataset"), width="stretch", hide_index=True)
    with category_col:
        category_columns = [
            column
            for column in overview["categorical_columns"]
            if column in filtered.columns and filtered[column].notna().any()
        ]
        st.markdown("**Categorical value distribution**")
        if not category_columns:
            st.info("No categorical columns with observed values are available.")
            return
        selected_column = st.selectbox(
            "Distribution column",
            options=category_columns,
            key=f"dataset_explorer_distribution_{dataset_name}",
        )
        distribution = categorical_distribution(filtered, selected_column)
        if distribution.empty:
            st.info("No observed values are available for this column.")
        else:
            figure = px.bar(
                distribution.sort_values("count"),
                x="count",
                y="value",
                orientation="h",
                color_discrete_sequence=[COLORS["cyan"]],
                hover_data={"share_pct": ":.2f", "count": ":,d"},
                labels={"count": "Rows", "value": selected_column},
            )
            st.plotly_chart(
                style_plotly_figure(
                    figure,
                    title=f"Most frequent values · {selected_column}",
                ),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            st.dataframe(distribution, width="stretch", hide_index=True)
