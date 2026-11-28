"""Interactive, source-isolated exploratory analysis across project CSV datasets."""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde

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
    discover_csv_datasets,
    load_csv_dataset,
)
from src.data_loader import PROJECT_ROOT
from src.dashboard.eda_service import (
    aggregate_time_series,
    categorical_columns,
    categorical_crosstab,
    categorical_summary,
    correlation_matrix,
    date_columns,
    discretize_numeric_column,
    duplicate_summary,
    grouped_numeric_statistics,
    iqr_outlier_review,
    missingness_summary,
    numeric_columns,
    numeric_pair_sample,
    numerical_summary,
    numeric_pivot_table,
    replacement_frequency_comparison,
)


_DEFAULT_DATASET = "data/processed/cybercrime_cleaned.csv"


def _header() -> None:
    page_header(
        "METHODS WORKSPACE · INTERACTIVE EXPLORATION",
        "Advanced EDA",
        "Explore distributions, relationships, time patterns, statistical summaries, "
        "and reversible demonstrations using one selected project dataset at a time. "
        "Analytical views are descriptive and never modify source files.",
    )


def _dataset_selector() -> tuple[DatasetRecord, pd.DataFrame] | None:
    try:
        catalog = discover_csv_datasets()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not discover project datasets: {escape(str(error))}")
        return None

    available = [record for record in catalog if record.error is None]
    if not available:
        st.info("No readable CSV datasets were found in the project data or EDA folders.")
        return None

    first_col, second_col = st.columns((0.8, 1.8), gap="medium")
    with first_col:
        category = st.selectbox(
            "Dataset category",
            options=("All categories", *DATASET_CATEGORIES),
            key="advanced_eda_category",
        )
    scoped = [
        record
        for record in available
        if category == "All categories" or record.category == category
    ]
    if not scoped:
        st.info("No readable datasets are available in this category.")
        return None

    options = [record.relative_path for record in scoped]
    default_index = options.index(_DEFAULT_DATASET) if _DEFAULT_DATASET in options else 0
    with second_col:
        selected_path = st.selectbox(
            "Dataset",
            options=options,
            index=default_index,
            format_func=lambda path: next(
                f"{Path(record.relative_path).name} · {record.category} · "
                f"{record.rows:,} × {record.columns}"
                for record in scoped
                if record.relative_path == path
            ),
            key="advanced_eda_dataset",
        )

    record = next(item for item in scoped if item.relative_path == selected_path)
    try:
        data = load_csv_dataset(selected_path)
    except (FileNotFoundError, OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Dataset could not be loaded: {escape(str(error))}")
        return None
    source_note(
        f"Source: {record.relative_path} · Category: {record.category}. "
        "Each analysis uses only this selected dataset; source files remain read-only."
    )
    columns = st.columns(4, gap="medium")
    metrics = (
        ("Rows", f"{len(data):,}", "Selected dataset"),
        ("Columns", f"{len(data.columns):,}", "Source schema"),
        ("Numeric fields", f"{len(numeric_columns(data)):,}", "Detected from dtypes"),
        ("Date fields", f"{len(date_columns(data)):,}", "Name and parseability checked"),
    )
    for column, (label, value, context) in zip(columns, metrics):
        with column:
            metric_card(label, value, context)
    return record, data


def _render_numeric_univariate(data: pd.DataFrame, dataset_key: str) -> None:
    fields = numeric_columns(data)
    if not fields:
        st.info("This dataset has no populated numeric fields for distribution analysis.")
        return
    column = st.selectbox(
        "Numeric variable",
        options=fields,
        key=f"advanced_eda_numeric_{dataset_key}",
    )
    values = pd.to_numeric(data[column], errors="coerce").dropna()
    if values.empty:
        st.info("The selected numeric field has no usable values.")
        return

    summary = numerical_summary(data, [column])
    st.dataframe(summary.drop(columns=["dataset"]), width="stretch", hide_index=True)
    histogram, box = st.columns((1.5, 0.8), gap="large")
    with histogram:
        figure = px.histogram(
            values.to_frame(name=column),
            x=column,
            nbins=35,
            histnorm="probability density",
            opacity=0.78,
            color_discrete_sequence=[COLORS["blue"]],
            labels={"x": column, "y": "Probability density"},
        )
        if values.nunique() > 2 and len(values) >= 3:
            sample = values
            if len(sample) > 20_000:
                sample = sample.sample(n=20_000, random_state=42)
            try:
                density = gaussian_kde(sample.to_numpy())
                x_values = np.linspace(float(values.min()), float(values.max()), 160)
                figure.add_trace(
                    go.Scatter(
                        x=x_values,
                        y=density(x_values),
                        mode="lines",
                        name="Kernel density estimate",
                        line={"color": COLORS["cyan"], "width": 2},
                    )
                )
            except (ValueError, np.linalg.LinAlgError):
                st.caption("A smooth density estimate is unavailable for this distribution.")
        st.plotly_chart(
            style_plotly_figure(figure, title=f"Distribution · {column}"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
    with box:
        figure = px.box(
            values.to_frame(name=column),
            y=column,
            points="outliers",
            color_discrete_sequence=[COLORS["cyan"]],
        )
        st.plotly_chart(
            style_plotly_figure(figure, title=f"Range and flagged points · {column}"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )

    outlier_summary, outliers = iqr_outlier_review(data, column)
    if outlier_summary is None:
        st.info("The selected field has no values to review with the IQR rule.")
    else:
        st.caption(
            "Potential outliers are observations outside Tukey's 1.5×IQR fences. "
            "This is a review heuristic, not evidence that a value is erroneous."
        )
        st.write(
            f"Q1 {outlier_summary['q1']:,.4g} · Q3 {outlier_summary['q3']:,.4g} · "
            f"IQR {outlier_summary['iqr']:,.4g} · "
            f"fences [{outlier_summary['lower_fence']:,.4g}, "
            f"{outlier_summary['upper_fence']:,.4g}] · "
            f"flagged {outlier_summary['outlier_count']:,} of "
            f"{outlier_summary['observed_count']:,} observed values."
        )
        if not outliers.empty:
            st.dataframe(outliers.head(25), width="stretch", hide_index=True)


def _render_categorical_univariate(data: pd.DataFrame, dataset_key: str) -> None:
    fields = categorical_columns(data)
    if not fields:
        st.info("This dataset has no populated categorical fields for frequency analysis.")
        return
    column = st.selectbox(
        "Categorical variable",
        options=fields,
        key=f"advanced_eda_category_field_{dataset_key}",
    )
    distribution = categorical_summary(data, column, limit=30)
    if distribution.empty:
        st.info("No values are available for this field.")
        return
    figure = px.bar(
        distribution.sort_values("count"),
        x="count",
        y="value",
        orientation="h",
        color_discrete_sequence=[COLORS["cyan"]],
        hover_data={"share_pct": ":.2f", "count": ":,d"},
        labels={"count": "Rows", "value": column},
    )
    st.plotly_chart(
        style_plotly_figure(figure, title=f"Most frequent values · {column}"),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
    )
    st.dataframe(distribution, width="stretch", hide_index=True)
    st.caption("Counts are row-based for the selected table; they are not incident counts.")


def _render_univariate(data: pd.DataFrame, dataset_key: str) -> None:
    section_heading(
        "UNIVARIATE ANALYSIS",
        "Understand individual variable distributions",
        "Use density histograms, box plots, frequency tables, descriptive statistics, "
        "and IQR-based review to inspect the shape and spread of one variable.",
    )
    numerical, categorical = st.columns(2, gap="large")
    with numerical:
        st.markdown("**Numerical variables**")
        _render_numeric_univariate(data, dataset_key)
    with categorical:
        st.markdown("**Categorical variables**")
        _render_categorical_univariate(data, dataset_key)


def _render_bivariate(data: pd.DataFrame, dataset_key: str) -> None:
    section_heading(
        "BIVARIATE ANALYSIS",
        "Compare pairs of variables",
        "Scatter plots, grouped summaries, box plots, and crosstabs reveal associations "
        "within this dataset. Association does not establish causation.",
    )
    numeric = numeric_columns(data)
    categorical = categorical_columns(data)
    if len(numeric) >= 2:
        left, right = st.columns(2, gap="medium")
        with left:
            x_column = st.selectbox(
                "X numeric variable",
                options=numeric,
                key=f"advanced_eda_scatter_x_{dataset_key}",
            )
        y_options = [column for column in numeric if column != x_column]
        with right:
            y_column = st.selectbox(
                "Y numeric variable",
                options=y_options,
                key=f"advanced_eda_scatter_y_{dataset_key}",
            )
        sample = numeric_pair_sample(data, x_column, y_column)
        if sample.empty:
            st.info("No complete numeric pairs are available for this selection.")
        else:
            correlation = sample[x_column].corr(sample[y_column])
            figure = px.scatter(
                sample,
                x=x_column,
                y=y_column,
                opacity=0.68,
                color_discrete_sequence=[COLORS["blue"]],
                labels={x_column: x_column, y_column: y_column},
            )
            st.plotly_chart(
                style_plotly_figure(
                    figure,
                    title=f"Numeric relationship · {x_column} vs {y_column}",
                ),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            st.caption(
                f"Pearson correlation in the plotted complete-case sample: "
                f"{correlation:.3f}. It describes linear association only; "
                "it does not establish causation."
            )
    else:
        st.info("At least two populated numeric fields are needed for a scatter plot.")

    if numeric and categorical:
        left, right = st.columns((0.65, 1.35), gap="large")
        with left:
            group_column = st.selectbox(
                "Grouping variable",
                options=categorical,
                key=f"advanced_eda_group_category_{dataset_key}",
            )
            value_column = st.selectbox(
                "Numeric variable to compare",
                options=numeric,
                key=f"advanced_eda_group_numeric_{dataset_key}",
            )
        grouped = grouped_numeric_statistics(data, group_column, value_column)
        with right:
            if grouped.empty:
                st.info("No complete numeric observations exist for the selected groups.")
            else:
                top_groups = grouped[group_column].tolist()
                box_data = data.loc[
                    data[group_column].isin(top_groups),
                    [group_column, value_column],
                ].copy()
                box_data[value_column] = pd.to_numeric(
                    box_data[value_column], errors="coerce"
                )
                box_data = box_data.dropna()
                figure = px.box(
                    box_data,
                    x=group_column,
                    y=value_column,
                    color_discrete_sequence=[COLORS["cyan"]],
                    points=False,
                )
                figure.update_xaxes(tickangle=-35)
                st.plotly_chart(
                    style_plotly_figure(
                        figure,
                        title=f"{value_column} by {group_column} · frequent groups",
                    ),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
        if not grouped.empty:
            st.dataframe(grouped, width="stretch", hide_index=True)
    else:
        st.info("Numeric-versus-categorical comparisons need both field types.")

    if len(categorical) >= 2:
        left, right = st.columns(2, gap="medium")
        with left:
            row_column = st.selectbox(
                "Crosstab rows",
                options=categorical,
                key=f"advanced_eda_crosstab_rows_{dataset_key}",
            )
        column_options = [column for column in categorical if column != row_column]
        with right:
            column_column = st.selectbox(
                "Crosstab columns",
                options=column_options,
                key=f"advanced_eda_crosstab_columns_{dataset_key}",
            )
        counts, row_shares = categorical_crosstab(data, row_column, column_column)
        if counts.empty:
            st.info("No paired non-missing categorical values are available.")
        else:
            heatmap, grouped_bar = st.columns(2, gap="large")
            with heatmap:
                figure = go.Figure(
                    go.Heatmap(
                        z=row_shares.to_numpy() * 100,
                        x=row_shares.columns.astype(str),
                        y=row_shares.index.astype(str),
                        colorscale=[[0, COLORS["surface"]], [1, COLORS["cyan"]]],
                        colorbar={"title": "Row share %"},
                        hovertemplate=(
                            f"{row_column}: %{{y}}<br>{column_column}: %{{x}}"
                            "<br>Within-row share: %{z:.1f}%<extra></extra>"
                        ),
                    )
                )
                st.plotly_chart(
                    style_plotly_figure(
                        figure,
                        title=f"Row-normalized crosstab · {row_column} × {column_column}",
                    ),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
            with grouped_bar:
                bar_data = counts.reset_index().melt(
                    id_vars=row_column,
                    var_name=column_column,
                    value_name="rows",
                )
                figure = px.bar(
                    bar_data,
                    x=row_column,
                    y="rows",
                    color=column_column,
                    barmode="group",
                    labels={"rows": "Rows"},
                )
                figure.update_xaxes(tickangle=-30)
                st.plotly_chart(
                    style_plotly_figure(
                        figure,
                        title=f"Grouped counts · {row_column} by {column_column}",
                    ),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
            st.dataframe(counts, width="stretch")
            st.caption("Only the 20 most frequent values per field are shown.")
    else:
        st.info("At least two populated categorical fields are needed for a crosstab.")


def _render_multivariate(data: pd.DataFrame, dataset_key: str) -> None:
    section_heading(
        "MULTIVARIATE ANALYSIS",
        "Explore several fields together",
        "Correlations, pairwise views, and grouped summaries can expose patterns that "
        "are not visible in one-variable summaries. Correlation does not establish causation.",
    )
    fields = numeric_columns(data)
    if len(fields) < 2:
        st.info("At least two populated numeric fields are needed for multivariate analysis.")
        return
    selected = st.multiselect(
        "Numeric fields for the correlation view (up to 12)",
        options=fields,
        default=fields[: min(8, len(fields))],
        key=f"advanced_eda_multivariate_fields_{dataset_key}",
    )
    if len(selected) > 12:
        st.warning("The heatmap is limited to the first 12 selected fields.")
        selected = selected[:12]
    if len(selected) >= 2:
        method = st.selectbox(
            "Correlation method",
            options=("pearson", "spearman"),
            key=f"advanced_eda_correlation_method_{dataset_key}",
            help="Spearman uses rank correlation; neither method implies causation.",
        )
        matrix = correlation_matrix(data, selected, method=method)
        if matrix.empty:
            st.info("There are not enough usable numeric values to compute correlations.")
        else:
            figure = go.Figure(
                go.Heatmap(
                    z=matrix.to_numpy(),
                    x=matrix.columns,
                    y=matrix.index,
                    zmin=-1,
                    zmax=1,
                    colorscale="RdBu",
                    reversescale=True,
                    colorbar={"title": method.title()},
                    hovertemplate="%{y} × %{x}<br>Correlation: %{z:.3f}<extra></extra>",
                )
            )
            st.plotly_chart(
                style_plotly_figure(figure, title=f"{method.title()} correlation matrix"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            st.dataframe(matrix.style.format("{:.3f}"), width="stretch")
    else:
        st.info("Select at least two numeric fields to calculate a correlation matrix.")

    if 2 <= len(selected) <= 4:
        pair_sample = data[selected].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair_sample) > 750:
            pair_sample = pair_sample.sample(n=750, random_state=42)
        if len(pair_sample) >= 2:
            figure = px.scatter_matrix(
                pair_sample,
                dimensions=selected,
                color_discrete_sequence=[COLORS["blue"]],
                opacity=0.55,
            )
            st.plotly_chart(
                style_plotly_figure(figure, title="Pairwise numeric relationships"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )

    categories = categorical_columns(data)
    if categories and selected:
        group_column = st.selectbox(
            "Group multiple numeric summaries by",
            options=categories,
            key=f"advanced_eda_multivariate_group_{dataset_key}",
        )
        measure_columns = st.multiselect(
            "Numeric fields to summarize by group",
            options=fields,
            default=selected[: min(3, len(selected))],
            key=f"advanced_eda_multivariate_group_fields_{dataset_key}",
        )
        summaries = []
        for column in measure_columns[:4]:
            grouped = grouped_numeric_statistics(data, group_column, column)
            if not grouped.empty:
                grouped.insert(1, "numeric_field", column)
                summaries.append(grouped)
        if summaries:
            st.dataframe(
                pd.concat(summaries, ignore_index=True),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No grouped numeric summaries are available for this selection.")


def _render_time_series(data: pd.DataFrame, dataset_key: str) -> None:
    section_heading(
        "TIME-SERIES ANALYSIS",
        "Aggregate valid date observations",
        "Choose a date field and a monthly or yearly interval. The page reports record "
        "counts, or an optional numeric aggregation; it does not forecast unsupported trends.",
    )
    fields = date_columns(data)
    if not fields:
        st.info(
            "No populated date-like columns passed the name and parseability checks "
            "for this dataset."
        )
        return
    date_column = st.selectbox(
        "Date field",
        options=fields,
        key=f"advanced_eda_date_field_{dataset_key}",
    )
    parsed = pd.to_datetime(data[date_column], format="mixed", errors="coerce")
    valid = parsed.dropna()
    if valid.empty:
        st.info("The selected date field has no parseable dates.")
        return
    lower, upper = valid.min().date(), valid.max().date()
    selected_range = st.date_input(
        "Date range",
        value=(lower, upper),
        min_value=lower,
        max_value=upper,
        key=f"advanced_eda_date_range_{dataset_key}",
    )
    if not isinstance(selected_range, tuple) or len(selected_range) != 2:
        st.caption("Select both a start and end date to render the time series.")
        return
    frequency = st.radio(
        "Aggregation interval",
        options=("month", "year"),
        horizontal=True,
        format_func=lambda value: value.title(),
        key=f"advanced_eda_frequency_{dataset_key}",
    )
    numeric = numeric_columns(data)
    selected_numeric = st.selectbox(
        "Optional numeric field",
        options=("Record count only", *numeric),
        key=f"advanced_eda_time_numeric_{dataset_key}",
    )
    aggregation = "sum"
    value_column = None
    if selected_numeric != "Record count only":
        value_column = selected_numeric
        aggregation = st.selectbox(
            "Numeric aggregation",
            options=("sum", "mean", "median"),
            key=f"advanced_eda_time_aggregation_{dataset_key}",
        )
    result, invalid_dates = aggregate_time_series(
        data,
        date_column,
        frequency=frequency,
        start_date=selected_range[0],
        end_date=selected_range[1],
        numeric_column=value_column,
        aggregation=aggregation,
    )
    st.caption(
        f"Invalid non-empty date values in the source field: {invalid_dates:,}. "
        "They are excluded from this date aggregation and remain unchanged in the dataset."
    )
    if result.empty:
        st.info("No valid observations fall within the selected date range.")
        return
    measure = "record_count" if value_column is None else f"{aggregation}_{value_column}"
    figure = px.line(
        result,
        x="period",
        y=measure,
        markers=True,
        color_discrete_sequence=[COLORS["cyan"]],
        labels={
            "period": "Period",
            measure: "Records" if value_column is None else f"{aggregation.title()} · {value_column}",
        },
    )
    st.plotly_chart(
        style_plotly_figure(
            figure,
            title=f"{frequency.title()} aggregation · {measure.replace('_', ' ')}",
        ),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
    )
    st.dataframe(result, width="stretch", hide_index=True)
    selected_dates = parsed.dt.normalize().between(
        pd.Timestamp(selected_range[0]),
        pd.Timestamp(selected_range[1]),
        inclusive="both",
    )
    date_parts = parsed.loc[selected_dates].dropna()
    if date_parts.dt.year.nunique() > 1:
        seasonal = (
            pd.DataFrame(
                {"year": date_parts.dt.year, "month": date_parts.dt.month},
                index=date_parts.index,
            )
            .groupby(["year", "month"], observed=True)
            .size()
            .rename("record_count")
            .reset_index()
        )
        seasonal["month_label"] = pd.to_datetime(
            seasonal["month"].astype(str),
            format="%m",
        ).dt.strftime("%b")
        month_order = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ]
        figure = px.line(
            seasonal,
            x="month_label",
            y="record_count",
            color="year",
            markers=True,
            category_orders={"month_label": month_order},
            color_discrete_sequence=px.colors.qualitative.Safe,
            labels={"month_label": "Calendar month", "record_count": "Records"},
        )
        st.plotly_chart(
            style_plotly_figure(
                figure,
                title="Month-of-year record pattern by observed year",
            ),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
        st.caption(
            "Seasonality view is shown only when at least two years are present. "
            "Unequal source coverage can affect comparisons; no forecast is produced."
        )


def _render_statistics_and_transformations(data: pd.DataFrame, dataset_key: str) -> None:
    section_heading(
        "STATISTICS & TRANSFORMATIONS",
        "Review summaries and reversible data operations",
        "Descriptive statistics reuse the project's shared EDA routines. Binning and "
        "value-replacement examples operate on temporary views only; no row is deleted or imputed.",
    )
    numerical = numerical_summary(data)
    if numerical.empty:
        st.info("No numeric variables with observed values are available.")
    else:
        st.markdown("**Mean, median, mode, variance, standard deviation, quartiles, and IQR**")
        st.dataframe(numerical.drop(columns=["dataset"]), width="stretch", hide_index=True)

    missing = missingness_summary(data)
    duplicates = duplicate_summary(data)
    metric_columns = st.columns(3, gap="medium")
    for column, (label, value, context) in zip(
        metric_columns,
        (
            ("Missing cells", f"{int(missing['missing_count'].sum()):,}", "Not imputed"),
            (
                "Duplicate rows",
                f"{duplicates['duplicate_rows_keep_all']:,}",
                f"{duplicates['duplicate_pct_of_rows']:.2f}% of rows · keep-all convention",
            ),
            (
                "Beyond first copy",
                f"{duplicates['duplicate_rows_beyond_first']:,}",
                "Exact row duplicates",
            ),
        ),
    ):
        with column:
            metric_card(label, value, context)

    nonzero_missing = missing.loc[missing["missing_count"].gt(0)].sort_values(
        "missing_count"
    )
    if not nonzero_missing.empty:
        figure = px.bar(
            nonzero_missing,
            x="missing_count",
            y="column",
            orientation="h",
            color_discrete_sequence=[COLORS["amber"]],
            hover_data={"missing_pct": ":.2f"},
            labels={"missing_count": "Missing cells", "column": "Field"},
        )
        st.plotly_chart(
            style_plotly_figure(figure, title="Missing values by field"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
        st.dataframe(missing, width="stretch", hide_index=True)
    else:
        st.caption("No missing cells were observed in the selected dataset.")

    numeric = numeric_columns(data)
    categories = categorical_columns(data)
    if len(categories) >= 2 and numeric:
        st.markdown("**Pivot table · numeric aggregation by two categorical fields**")
        pivot_columns = st.columns(4, gap="medium")
        with pivot_columns[0]:
            pivot_row = st.selectbox(
                "Pivot rows",
                options=categories,
                key=f"advanced_eda_pivot_row_{dataset_key}",
            )
        with pivot_columns[1]:
            pivot_column_options = [
                column for column in categories if column != pivot_row
            ]
            pivot_column = st.selectbox(
                "Pivot columns",
                options=pivot_column_options,
                key=f"advanced_eda_pivot_column_{dataset_key}",
            )
        with pivot_columns[2]:
            pivot_value = st.selectbox(
                "Pivot numeric value",
                options=numeric,
                key=f"advanced_eda_pivot_value_{dataset_key}",
            )
        with pivot_columns[3]:
            pivot_aggregation = st.selectbox(
                "Pivot aggregation",
                options=("mean", "sum", "median"),
                key=f"advanced_eda_pivot_aggregation_{dataset_key}",
            )
        pivot = numeric_pivot_table(
            data,
            pivot_row,
            pivot_column,
            pivot_value,
            aggregation=pivot_aggregation,
        )
        if pivot.empty:
            st.info("No complete numeric observations are available for this pivot.")
        else:
            st.dataframe(pivot, width="stretch")
            st.caption("The pivot is limited to the 15 most frequent values per category.")

    transform_col, replace_col = st.columns(2, gap="large")
    with transform_col:
        st.markdown("**Discretization / binning**")
        if numeric:
            field = st.selectbox(
                "Numeric field to bin",
                options=numeric,
                key=f"advanced_eda_bin_field_{dataset_key}",
            )
            bins = st.slider(
                "Number of bins",
                min_value=3,
                max_value=10,
                value=5,
                key=f"advanced_eda_bin_count_{dataset_key}",
            )
            binned = discretize_numeric_column(data, field, bins=bins)
            if binned.empty:
                st.info("At least two distinct numeric values are needed for binning.")
            else:
                figure = px.bar(
                    binned,
                    x="bin",
                    y="count",
                    color_discrete_sequence=[COLORS["blue"]],
                    labels={"bin": "Interval", "count": "Rows"},
                )
                st.plotly_chart(
                    style_plotly_figure(figure, title=f"Temporary bins · {field}"),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
        else:
            st.info("No numeric fields are available to bin.")

    with replace_col:
        st.markdown("**Value-replacement demonstration**")
        if categories:
            field = st.selectbox(
                "Categorical field",
                options=categories,
                key=f"advanced_eda_replace_field_{dataset_key}",
            )
            values = data[field].dropna().value_counts().index.tolist()[:100]
            if values:
                source_value = st.selectbox(
                    "Observed value to replace in temporary view",
                    options=values,
                    format_func=str,
                    key=f"advanced_eda_replace_value_{dataset_key}",
                )
                replacement = st.text_input(
                    "Replacement label",
                    key=f"advanced_eda_replacement_{dataset_key}",
                )
                if replacement:
                    comparison = replacement_frequency_comparison(
                        data, field, source_value, replacement
                    )
                    st.dataframe(
                        comparison.head(25),
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption("This comparison does not write the replacement to source data.")
            else:
                st.info("No non-missing values are available in this field.")
        else:
            st.info("No categorical fields are available for a replacement example.")


def render_advanced_eda() -> None:
    """Render the dynamic, non-destructive Advanced EDA workspace."""
    _header()
    selected = _dataset_selector()
    if selected is None:
        return
    record, data = selected
    key = record.relative_path.replace("/", "_").replace(".", "_")
    tabs = st.tabs(
        [
            "Univariate",
            "Bivariate",
            "Multivariate",
            "Time series",
            "Statistics & transformations",
        ]
    )
    with tabs[0]:
        _render_univariate(data, key)
    with tabs[1]:
        _render_bivariate(data, key)
    with tabs[2]:
        _render_multivariate(data, key)
    with tabs[3]:
        _render_time_series(data, key)
    with tabs[4]:
        _render_statistics_and_transformations(data, key)
    _render_saved_eda_outputs()


def _render_saved_eda_outputs() -> None:
    """Expose existing project outputs for browsing without regenerating them."""
    with st.expander("Browse saved EDA tables and visualizations", expanded=False):
        table_directory = PROJECT_ROOT / "reports" / "eda" / "tables"
        figure_directory = PROJECT_ROOT / "figures" / "eda"
        table_paths = (
            sorted(table_directory.glob("*.csv"))
            if table_directory.is_dir()
            else []
        )
        figure_paths = (
            sorted(
                path
                for path in figure_directory.rglob("*")
                if path.is_file()
                and path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp"}
            )
            if figure_directory.is_dir()
            else []
        )
        tables_column, figures_column = st.columns(2, gap="large")
        with tables_column:
            st.markdown("**Saved analytical tables**")
            if not table_paths:
                st.caption("No saved EDA tables are available.")
            else:
                selected_table = st.selectbox(
                    "Table",
                    options=table_paths,
                    format_func=lambda path: path.name,
                    key="advanced_eda_saved_table",
                )
                try:
                    table = load_csv_dataset(
                        selected_table.relative_to(PROJECT_ROOT).as_posix()
                    )
                except (FileNotFoundError, OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
                    st.error(f"Saved EDA table could not be opened: {escape(str(error))}")
                else:
                    st.dataframe(table.head(250), width="stretch", hide_index=True)
                    st.caption(
                        f"{len(table):,} rows × {len(table.columns):,} columns · "
                        "showing at most 250 rows."
                    )
        with figures_column:
            st.markdown("**Saved EDA visualizations**")
            if not figure_paths:
                st.caption("No saved EDA visualizations are available.")
            else:
                selected_figure = st.selectbox(
                    "Visualization",
                    options=figure_paths,
                    format_func=lambda path: path.relative_to(figure_directory).as_posix(),
                    key="advanced_eda_saved_figure",
                )
                st.image(str(selected_figure), width="stretch")
