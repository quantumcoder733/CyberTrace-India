"""Discover, load, summarize, and filter project CSV datasets without mutation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT, load_dataset
from src.dashboard.config import DATA_DIR, EDA_TABLES_DIR
from src.eda.overview import build_dataset_overview
from src.eda.statistical_summary import summarize_numeric


DATASET_CATEGORIES = (
    "Official NCRB",
    "I4C",
    "News coverage",
    "Supporting analytical datasets",
)


@dataclass(frozen=True)
class DatasetRecord:
    """Catalog metadata for one discovered tabular CSV file."""

    relative_path: str
    category: str
    rows: int | None
    columns: int | None
    error: str | None = None

    @property
    def display_name(self) -> str:
        return Path(self.relative_path).name

    @property
    def source(self) -> str:
        return self.relative_path


def _category_for_path(relative_path: str) -> str:
    normalized = relative_path.casefold().replace("\\", "/")
    filename = Path(normalized).name
    if "data/official/" in normalized and "ncrb" in filename:
        return "Official NCRB"
    if "data/official/" in normalized and "i4c" in filename:
        return "I4C"
    if filename in {"cybercrime-news-sample.csv", "cybercrime_cleaned.csv"}:
        return "News coverage"
    return "Supporting analytical datasets"


def _read_csv(path: Path) -> pd.DataFrame:
    """Read CSV values faithfully; keep identifiers and qualified amounts as text."""
    if path.name == "cybercrime-news-sample.csv":
        return load_dataset(path)
    if path.name == "i4c_financial_fraud_aggregates.csv":
        return pd.read_csv(
            path,
            dtype={"value": "string"},
            low_memory=False,
        )
    return pd.read_csv(
        path,
        dtype={"article_id": "string"},
        low_memory=False,
    )


def _resolve_csv_path(relative_path: str) -> Path:
    candidate = (PROJECT_ROOT / relative_path).resolve()
    allowed_roots = (DATA_DIR.resolve(), EDA_TABLES_DIR.resolve())
    if candidate.suffix.casefold() != ".csv" or not candidate.is_file():
        raise FileNotFoundError(f"CSV dataset is unavailable: {relative_path}")
    if not any(candidate.is_relative_to(root) for root in allowed_roots):
        raise ValueError("Dataset path must resolve inside data/ or reports/eda/tables/.")
    return candidate


@st.cache_data(show_spinner=False)
def discover_csv_datasets() -> tuple[DatasetRecord, ...]:
    """Find CSV datasets under data/ and the generated EDA tables directory."""
    paths = sorted(
        {
            *DATA_DIR.rglob("*.csv"),
            *EDA_TABLES_DIR.rglob("*.csv"),
        },
        key=lambda path: path.relative_to(PROJECT_ROOT).as_posix().casefold(),
    )
    records: list[DatasetRecord] = []
    for path in paths:
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        try:
            data = _read_csv(path)
        except (
            OSError,
            UnicodeError,
            ValueError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as error:
            records.append(
                DatasetRecord(
                    relative_path=relative,
                    category=_category_for_path(relative),
                    rows=None,
                    columns=None,
                    error=str(error),
                )
            )
        else:
            records.append(
                DatasetRecord(
                    relative_path=relative,
                    category=_category_for_path(relative),
                    rows=int(data.shape[0]),
                    columns=int(data.shape[1]),
                )
            )
    return tuple(records)


@st.cache_data(show_spinner=False)
def discover_non_csv_data_artifacts() -> pd.DataFrame:
    """List non-tabular data artifacts without attempting to decode them as tables."""
    supported = {".json", ".npz", ".pdf"}
    paths = sorted(
        (
            path
            for path in DATA_DIR.rglob("*")
            if path.is_file() and path.suffix.casefold() in supported
        ),
        key=lambda path: path.relative_to(PROJECT_ROOT).as_posix().casefold(),
    )
    return pd.DataFrame(
        [
            {
                "artifact": path.relative_to(PROJECT_ROOT).as_posix(),
                "format": path.suffix.lstrip(".").upper(),
                "size_bytes": path.stat().st_size,
                "preview": "Not a tabular CSV; not opened or modified by this page",
            }
            for path in paths
        ],
        columns=["artifact", "format", "size_bytes", "preview"],
    )


@st.cache_data(show_spinner=False)
def load_csv_dataset(relative_path: str) -> pd.DataFrame:
    """Load one catalogued CSV without altering its source file."""
    path = _resolve_csv_path(relative_path)
    return _read_csv(path)


def profile_dataset(data: pd.DataFrame, dataset_name: str) -> dict[str, Any]:
    """Use the project's EDA schema profiler and add per-column memory details."""
    overview = build_dataset_overview(data, dataset_name=dataset_name)
    columns = []
    for profile in overview["columns_profile"]:
        column = str(profile["column"])
        columns.append(
            {
                **profile,
                "memory_usage_bytes": int(
                    data[column].memory_usage(index=False, deep=True)
                ),
            }
        )
    overview["columns_profile"] = columns
    return overview


def numerical_summary(data: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Reuse the EDA numerical-summary implementation for a selected dataset."""
    numeric_columns = [
        str(column)
        for column in data.select_dtypes(include=["number"]).columns
        if not pd.api.types.is_bool_dtype(data[column].dtype)
    ]
    return summarize_numeric(data, numeric_columns, dataset_name=dataset_name)


def categorical_distribution(
    data: pd.DataFrame,
    column: str,
    *,
    limit: int = 25,
) -> pd.DataFrame:
    """Count observed scalar values, including missingness, without label rewriting."""
    if column not in data:
        return pd.DataFrame(columns=["value", "count", "share_pct"])
    labels = data[column].astype("string").fillna("(Missing)")
    counts = labels.value_counts(dropna=False).head(limit)
    result = counts.rename_axis("value").rename("count").reset_index()
    if len(data):
        result["share_pct"] = result["count"] / len(data) * 100
    else:
        result["share_pct"] = pd.Series(dtype="float64")
    return result


def apply_dataset_filters(
    data: pd.DataFrame,
    *,
    search_text: str = "",
    filter_column: str | None = None,
    selected_values: tuple[Any, ...] | list[Any] = (),
    numeric_bounds: tuple[float, float] | None = None,
    date_bounds: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    column_search: str = "",
) -> pd.DataFrame:
    """Apply UI filters to a copy; callers never modify the source frame."""
    if data.empty:
        return data.copy()

    mask = pd.Series(True, index=data.index)
    if search_text.strip():
        query = search_text.strip()
        matches = data.astype("string").apply(
            lambda column: column.str.contains(query, case=False, regex=False, na=False)
        )
        mask &= matches.any(axis=1)

    if filter_column and filter_column in data.columns:
        series = data[filter_column]
        if selected_values:
            mask &= series.isin(selected_values)
        if numeric_bounds is not None:
            numeric = pd.to_numeric(series, errors="coerce")
            mask &= numeric.between(numeric_bounds[0], numeric_bounds[1], inclusive="both")
        if date_bounds is not None:
            dates = pd.to_datetime(series, format="mixed", errors="coerce")
            mask &= dates.between(date_bounds[0], date_bounds[1], inclusive="both")
        if column_search.strip():
            mask &= series.astype("string").str.contains(
                column_search.strip(),
                case=False,
                regex=False,
                na=False,
            )
    return data.loc[mask].copy()
