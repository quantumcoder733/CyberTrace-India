"""Reusable, non-destructive transformations for the article metadata dataset."""

from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.data_loader import DEFAULT_DATA_PATH, PROJECT_ROOT, load_dataset
from src.data_validator import (
    build_quality_report,
    compare_supporting_aggregates,
    get_duplicate_counts,
    validate_column_consistency,
)


DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cybercrime_cleaned.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.md"

CATEGORICAL_COLUMNS = {
    "country",
    "state",
    "city",
    "continent",
    "tone",
    "tone_label",
}
MULTI_VALUE_COLUMNS = {"themes", "keywords", "organisations", "places", "matched_terms"}


def _standardize_column_name(name: object) -> str:
    """Convert a label to lowercase snake_case while keeping it readable."""
    value = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    return value.strip("_")


def _normalize_multi_value(value: object) -> object:
    """Normalize each semicolon-delimited token without dropping or reordering it."""
    if pd.isna(value):
        return pd.NA

    tokens = []
    for token in str(value).split(";"):
        normalized = re.sub(r"\s+", " ", token).strip().lower()
        if normalized:
            tokens.append(normalized)
    return "; ".join(tokens) if tokens else pd.NA


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy, retaining every input row and its source columns."""
    cleaned = data.copy(deep=True)
    renamed = [_standardize_column_name(column) for column in cleaned.columns]
    if len(set(renamed)) != len(renamed):
        raise ValueError("Column-name standardization would create duplicate columns.")
    cleaned.columns = renamed

    if "date" not in cleaned.columns:
        raise ValueError("The input dataset must contain a 'date' column.")

    text_columns = [
        column
        for column in cleaned.columns
        if pd.api.types.is_string_dtype(cleaned[column].dtype)
        or pd.api.types.is_object_dtype(cleaned[column].dtype)
    ]
    for column in text_columns:
        values = cleaned[column].astype("string").str.strip()
        cleaned[column] = values.mask(values.eq(""), pd.NA)

    # Keep the source date string beside the parsed date for auditability and
    # to retain invalid source values in the processed copy.
    if "date_raw" in cleaned.columns:
        raise ValueError("Input already contains 'date_raw'; refusing to overwrite it.")
    cleaned["date_raw"] = cleaned["date"].astype("string")

    for column in CATEGORICAL_COLUMNS.intersection(cleaned.columns):
        values = cleaned[column].astype("string")
        cleaned[column] = values.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()

    for column in MULTI_VALUE_COLUMNS.intersection(cleaned.columns):
        cleaned[column] = cleaned[column].map(_normalize_multi_value).astype("string")

    if "priority" in cleaned.columns:
        priority_original = cleaned["priority"]
        cleaned["priority"] = pd.to_numeric(priority_original, errors="coerce")
        cleaned["priority_parse_invalid"] = (
            priority_original.notna() & cleaned["priority"].isna()
        ).astype(bool)

    parsed_date = pd.to_datetime(cleaned["date"], format="%Y-%m-%d", errors="coerce")
    cleaned["date_parse_invalid"] = (cleaned["date"].notna() & parsed_date.isna()).astype(bool)
    cleaned["date"] = parsed_date

    # Nullable integers preserve missing or unparseable dates rather than
    # coercing their derived components to zero.
    for output_column, date_component in (
        ("year", "year"),
        ("month_num", "month"),
        ("day", "day"),
    ):
        cleaned[output_column] = parsed_date.dt.__getattribute__(date_component).astype("Int64")
    cleaned["weekday"] = parsed_date.dt.day_name().astype("string")

    if "month" in cleaned.columns:
        source_month = cleaned["month"].astype("string")
        date_month = parsed_date.dt.strftime("%Y-%m").astype("string")
        cleaned["month_mismatch"] = (source_month != date_month).astype("boolean")
        cleaned.loc[parsed_date.isna() | source_month.isna(), "month_mismatch"] = pd.NA

    return cleaned


def run_cleaning_pipeline(
    input_path: str | Path = DEFAULT_DATA_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Clean the primary CSV, write its audit report, and retain every row."""
    source_path = Path(input_path)
    processed_path = Path(output_path)
    quality_report_path = Path(report_path)

    original = load_dataset(source_path)
    cleaned = clean_dataset(original)
    schema_result = validate_column_consistency(cleaned)
    if schema_result["missing_expected"]:
        raise ValueError(
            "Primary dataset is missing required columns: "
            + ", ".join(schema_result["missing_expected"])
        )
    if len(cleaned) != len(original):
        raise RuntimeError("Cleaning changed the number of source records.")

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed_path, index=False, date_format="%Y-%m-%d")

    aggregate_findings = compare_supporting_aggregates(
        original, source_path.parent, primary_filename=source_path.name
    )
    report = build_quality_report(
        original, cleaned, aggregate_findings, source_name=source_path.name
    )
    quality_report_path.parent.mkdir(parents=True, exist_ok=True)
    quality_report_path.write_text(report, encoding="utf-8")

    return {
        "input_path": source_path,
        "output_path": processed_path,
        "report_path": quality_report_path,
        "original_rows": len(original),
        "processed_rows": len(cleaned),
        "original_duplicates": get_duplicate_counts(original),
        "processed_duplicates": get_duplicate_counts(cleaned),
        "aggregate_findings": aggregate_findings,
    }


if __name__ == "__main__":
    result = run_cleaning_pipeline()
    print(
        f"Processed {result['processed_rows']} rows to {result['output_path']} "
        f"and wrote {result['report_path']}."
    )
