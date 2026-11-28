"""Dataset dimensions, schema, measurement scales, and memory profiles."""

from typing import Any

import pandas as pd


IDENTIFIER_COLUMNS = {"article_id", "api_url", "source_url", "doi"}
ORDINAL_COLUMNS = {"priority", "tone", "tone_label", "region_type", "record_type"}
CARDINALITY_MIN_UNIQUE = 500
CARDINALITY_MIN_RATIO = 0.5


def _measurement_scale(column: str, series: pd.Series) -> str:
    name = str(column).lower()
    if name in IDENTIFIER_COLUMNS or name.endswith("_id") or name.endswith("_url"):
        return "identifier"
    if pd.api.types.is_datetime64_any_dtype(series.dtype) or name in {
        "date",
        "date_raw",
        "month",
        "as_of_date",
        "weekday",
    }:
        return "temporal"
    if name in ORDINAL_COLUMNS:
        return "ordinal / categorical"
    if pd.api.types.is_bool_dtype(series.dtype):
        return "binary"
    if pd.api.types.is_numeric_dtype(series.dtype):
        if (
            name.startswith(
                (
                    "cases_",
                    "articles",
                    "families",
                    "patent_families",
                    "all_patent_families",
                )
            )
            or name.endswith(("_count", "_year", "_authors", "_citations"))
            or name
            in {
                "articles",
                "article_count",
                "labelled_articles",
                "papers",
                "all_papers",
                "all_news_articles",
                "population_2024_lakhs",
                "citations",
            }
        ):
            return "ratio / count"
        if name in {"year", "period_start_year", "period_end_year"}:
            return "temporal"
        if "rate" in name or "pct" in name or "share" in name or "lift" in name:
            return "ratio / rate"
        return "numeric; scale requires source definition"
    return "nominal / categorical"


def build_dataset_overview(
    data: pd.DataFrame,
    dataset_name: str,
    dataset_kind: str = "independent dataset",
) -> dict[str, Any]:
    """Describe one dataset without joining it to any other source."""
    columns = []
    for column in data.columns:
        series = data[column]
        unique_count = int(series.nunique(dropna=True))
        measurement_scale = _measurement_scale(str(column), series)
        is_identifier = measurement_scale == "identifier"
        is_categorical = (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ) and measurement_scale not in {"identifier", "temporal"}
        cardinality_ratio = unique_count / len(data) if len(data) else 0.0
        columns.append(
            {
                "column": str(column),
                "dtype": str(series.dtype),
                "measurement_scale": measurement_scale,
                "unique_non_missing": unique_count,
                "missing_count": int(series.isna().sum()),
                "missing_pct": (
                    float(series.isna().mean() * 100) if len(series) else 0.0
                ),
                "high_cardinality": bool(
                    len(data) > 0
                    and (is_identifier or is_categorical)
                    and (
                        unique_count >= CARDINALITY_MIN_UNIQUE
                        or (
                            unique_count >= 50
                            and cardinality_ratio >= CARDINALITY_MIN_RATIO
                        )
                    )
                ),
            }
        )

    if dataset_kind == "news_articles":
        observation_unit = "article metadata record; not a verified incident"
        note = (
            "Counts describe records in the media sample, not actual cybercrime "
            "incidence, complaints, victims, or transactions."
        )
    elif dataset_kind == "ncrb_state":
        observation_unit = "State/UT-year registered-case count or official subtotal"
        note = "NCRB registered cases are not individual complaints or transactions."
    elif dataset_kind == "ncrb_crime_head":
        observation_unit = "crime-head-year registered-case count or official subtotal"
        note = "Rows marked as subtotals/totals are not additional crime-head categories."
    elif dataset_kind == "i4c":
        observation_unit = "qualified aggregate statement"
        note = (
            "Values retain their source period, qualifier, unit, and source system; "
            "they are not an annual time series."
        )
    else:
        observation_unit = "as documented by this source's rows and columns"
        note = "This table is profiled independently; its counts are not assumed comparable."

    return {
        "dataset": dataset_name,
        "dataset_kind": dataset_kind,
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "column_names": [str(column) for column in data.columns],
        "numeric_columns": [
            str(column)
            for column in data.columns
            if pd.api.types.is_numeric_dtype(data[column].dtype)
            and not pd.api.types.is_bool_dtype(data[column].dtype)
        ],
        "categorical_columns": [
            str(column)
            for column in data.columns
            if (
                pd.api.types.is_object_dtype(data[column].dtype)
                or pd.api.types.is_string_dtype(data[column].dtype)
                or isinstance(data[column].dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(data[column].dtype)
            )
            and _measurement_scale(str(column), data[column])
            not in {"identifier", "temporal"}
        ],
        "memory_usage_bytes": int(data.memory_usage(index=True, deep=True).sum()),
        "observation_unit": observation_unit,
        "interpretation_note": note,
        "columns_profile": columns,
    }
