"""Reusable formatting and extraction for source-qualified I4C statements."""

from typing import Any

import pandas as pd

from src.dashboard.data_service import get_i4c_measure


I4C_MEASURE_ORDER = (
    "financial_fraud_complaints",
    "reported_financial_amount",
    "amount_marked_as_lien",
    "fir_registered",
    "complaints_covered_by_amount_saved_statement",
    "financial_amount_saved",
)


def extract_i4c_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Return only the I4C statements present in the source, preserving their fields."""
    if data.empty:
        return data.copy()
    if "measure" not in data.columns:
        raise ValueError("I4C data must contain a 'measure' column.")
    rows = []
    for measure in I4C_MEASURE_ORDER:
        statement = get_i4c_measure(data, measure)
        if statement is not None:
            rows.append(statement)
    if not rows:
        return data.iloc[0:0].copy()
    return pd.DataFrame(rows, columns=data.columns).reset_index(drop=True)


def _present(value: Any) -> bool:
    return value is not None and not pd.isna(value) and str(value).strip() != ""


def _text(value: Any) -> str:
    return str(value).strip() if _present(value) else ""


def _format_number(raw_value: Any) -> str | None:
    if not _present(raw_value):
        return None
    raw = str(raw_value).strip()
    numeric = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return raw
    if float(numeric).is_integer():
        return f"{int(numeric):,}"
    if "." in raw:
        precision = len(raw.partition(".")[2])
        return f"{numeric:,.{precision}f}"
    return f"{numeric:,.2f}"


def _period_description(row: pd.Series) -> str:
    start = row.get("period_start_year")
    end = row.get("period_end_year")
    if _present(start) and _present(end):
        return f"{int(float(start))}–{int(float(end))} aggregate; not annual"
    as_of = row.get("as_of_date")
    if _present(as_of):
        parsed = pd.to_datetime(as_of, errors="coerce")
        if pd.notna(parsed):
            return f"As of {parsed:%d %b %Y}"
    return "Period not specified in this statement"


def format_i4c_value(row: pd.Series | None) -> tuple[str, str]:
    """Format a statement without dropping its qualifier, precision, unit, or period."""
    if row is None:
        return "Unavailable", "No statement for this measure is present in the source file."

    number = _format_number(row.get("value"))
    if number is None:
        display_value = "Unavailable"
    else:
        qualifier = _text(row.get("qualifier"))
        currency = _text(row.get("currency"))
        prefix = f"{qualifier.capitalize()} " if qualifier else ""
        if currency.casefold() == "inr":
            display_value = f"{prefix}₹{number}"
        else:
            display_value = f"{prefix}{number}"

        unit = _text(row.get("value_unit"))
        if unit:
            display_value = f"{display_value} {unit}"

    source_system = row.get("source_system")
    source_label = (
        str(source_system).strip()
        if _present(source_system)
        else "Source system unavailable"
    )
    return display_value, f"{_period_description(row)} · {source_label}"


def numeric_i4c_value(data: pd.DataFrame, measure: str) -> float | None:
    """Return a chartable source value, or None when the statement/value is absent."""
    statement = get_i4c_measure(data, measure)
    if statement is None or not _present(statement.get("value")):
        return None
    numeric = pd.to_numeric(pd.Series([statement["value"]]), errors="coerce").iloc[0]
    return None if pd.isna(numeric) else float(numeric)
