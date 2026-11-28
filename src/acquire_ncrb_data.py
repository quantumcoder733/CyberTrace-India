"""Acquire, structure, and validate official NCRB/I4C cybercrime statistics."""

from __future__ import annotations

from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import re
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = PROJECT_ROOT / "data" / "official"
PIB_RELEASE_URL = (
    "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2287039&lang=1&reg=48"
)
NCRB_TABLE_URL = "https://www.ncrb.mha.gov.in/uploads/files/TABLE9A12.pdf"
NCRP_PORTAL_URL = "https://cybercrime.gov.in/home"

YEAR_COLUMNS = [f"cases_{year}" for year in range(2020, 2025)]
STATE_COLUMNS = [
    "state_ut",
    "region_type",
    *YEAR_COLUMNS,
    "population_2024_lakhs",
    "crime_rate_2024_per_lakh",
    "chargesheeting_rate_2024",
]
CRIME_COLUMNS = ["crime_head", "record_type", *YEAR_COLUMNS]

TOTAL_LABELS = {
    "TOTAL STATE(S)": "Official total - States",
    "TOTAL UT(S)": "Official total - Union Territories",
    "TOTAL (ALL INDIA)": "Official total - All India",
}
PDF_TOTAL_LABELS = {
    "TOTAL STATE(S)": "TOTAL STATE(S)",
    "TOTAL UT(S)": "TOTAL UT(S)",
    "TOTAL ALL INDIA": "TOTAL (ALL INDIA)",
}

FINANCIAL_METRICS = [
    {
        "period_start_year": 2021,
        "period_end_year": 2025,
        "as_of_date": pd.NA,
        "source_system": "NCRP & CFCFRMS (as stated in PIB release)",
        "measure": "financial_fraud_complaints",
        "value": "6589201",
        "value_unit": "complaints",
        "qualifier": "more than",
        "currency": pd.NA,
        "source_text": (
            "from the year 2021 to 2025, the total number of financial frauds "
            "complaints on NCRP are more than 6589201"
        ),
    },
    {
        "period_start_year": 2021,
        "period_end_year": 2025,
        "as_of_date": pd.NA,
        "source_system": "NCRP & CFCFRMS (as stated in PIB release)",
        "measure": "reported_financial_amount",
        "value": "55050",
        "value_unit": "crore",
        "qualifier": "more than",
        "currency": "INR",
        "source_text": "the total amount reported is more than INR 55050 Crores",
    },
    {
        "period_start_year": 2021,
        "period_end_year": 2025,
        "as_of_date": pd.NA,
        "source_system": "NCRP & CFCFRMS (as stated in PIB release)",
        "measure": "amount_marked_as_lien",
        "value": "8189",
        "value_unit": "crore",
        "qualifier": "more than",
        "currency": "INR",
        "source_text": "the total amount marked as Lien is more than INR 8189 Crores",
    },
    {
        "period_start_year": 2021,
        "period_end_year": 2025,
        "as_of_date": pd.NA,
        "source_system": "NCRP & CFCFRMS (as stated in PIB release)",
        "measure": "fir_registered",
        "value": "195760",
        "value_unit": "FIRs",
        "qualifier": "more than",
        "currency": pd.NA,
        "source_text": "the number of FIRs registered is more than 195760",
    },
    {
        "period_start_year": pd.NA,
        "period_end_year": pd.NA,
        "as_of_date": "2026-06-30",
        "source_system": "CFCFRMS (I4C)",
        "measure": "complaints_covered_by_amount_saved_statement",
        "value": "32.80",
        "value_unit": "lakh complaints",
        "qualifier": "more than",
        "currency": pd.NA,
        "source_text": (
            "till 30.06.2026, ... more than Rs. 11,158 Crore has been saved "
            "in more than 32.80 lakh complaints"
        ),
    },
    {
        "period_start_year": pd.NA,
        "period_end_year": pd.NA,
        "as_of_date": "2026-06-30",
        "source_system": "CFCFRMS (I4C)",
        "measure": "financial_amount_saved",
        "value": "11158",
        "value_unit": "crore",
        "qualifier": "more than",
        "currency": "INR",
        "source_text": "till 30.06.2026, financial amount of more than Rs. 11,158 Crore has been saved",
    },
]


class _ReleaseTableParser(HTMLParser):
    """Read top-level HTML tables from the official PIB release."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.table_depth = 0
        self.in_row = False
        self.in_cell = False
        self.cell_parts: list[str] = []
        self.current_row: list[str] = []
        self.current_table: list[list[str]] = []
        self.tables: list[list[list[str]]] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        del _attrs
        if tag == "table":
            if self.table_depth == 0:
                self.current_table = []
            self.table_depth += 1
        elif tag == "tr" and self.table_depth == 1:
            self.in_row = True
            self.current_row = []
        elif tag in {"td", "th"} and self.in_row:
            self.in_cell = True
            self.cell_parts = []
        elif tag == "br" and self.in_cell:
            self.cell_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self.in_cell:
            self.current_row.append(" ".join("".join(self.cell_parts).split()))
            self.in_cell = False
        elif tag == "tr" and self.in_row:
            if self.current_row:
                self.current_table.append(self.current_row)
            self.in_row = False
        elif tag == "table" and self.table_depth:
            self.table_depth -= 1
            if self.table_depth == 0 and self.current_table:
                self.tables.append(self.current_table)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cell_parts.append(data)


def _download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "CYBERTRACE-INDIA research project"})
    with urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"Official source returned HTTP {response.status}: {url}")
        return response.read()


def _parse_number(value: str, integer: bool = True) -> int | float | Any:
    cleaned = value.strip().replace(",", "")
    if cleaned in {"", "-", "—"}:
        return pd.NA
    try:
        return int(cleaned) if integer else float(cleaned)
    except ValueError as error:
        raise ValueError(f"Unexpected numeric value in official source: {value!r}") from error


def parse_pib_release(html: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract the two published annexure tables without inferring any values."""
    parser = _ReleaseTableParser()
    parser.feed(html)
    if len(parser.tables) < 2:
        raise ValueError("PIB release did not contain both annexure tables.")

    state_rows = parser.tables[0]
    crime_rows = parser.tables[1]
    expected_years = ["2020", "2021", "2022", "2023", "2024"]
    if state_rows[0][1:] != ["State/UT", *expected_years]:
        raise ValueError(f"Unexpected state annexure header: {state_rows[0]!r}")
    if crime_rows[0][1:] != ["Crime Head", *expected_years]:
        raise ValueError(f"Unexpected crime-head annexure header: {crime_rows[0]!r}")

    states: list[dict[str, Any]] = []
    for row in state_rows[1:]:
        if len(row) < 7:
            continue
        serial, label, *values = row[:7]
        if label in TOTAL_LABELS:
            region_type = TOTAL_LABELS[label]
        elif serial.isdigit() and 1 <= int(serial) <= 28:
            region_type = "State"
        elif serial.isdigit() and 29 <= int(serial) <= 36:
            region_type = "Union Territory"
        else:
            continue
        if len(values) != 5:
            raise ValueError(f"Unexpected annual values for state/UT row {label!r}.")
        states.append(
            {
                "state_ut": label,
                "region_type": region_type,
                **{
                    f"cases_{year}": _parse_number(value)
                    for year, value in zip(expected_years, values)
                },
            }
        )

    crimes: list[dict[str, Any]] = []
    for row in crime_rows[1:]:
        if len(row) < 7:
            continue
        serial, label, *values = row[:7]
        if len(values) != 5:
            raise ValueError(f"Unexpected annual values for crime-head row {label!r}.")
        if serial.isdigit():
            record_type = "Crime head"
        elif serial in {"A", "B", "C"}:
            record_type = "Section subtotal"
        elif label == "Total Cyber Crimes (A+B+C)":
            record_type = "Official total - All India"
        else:
            continue
        crimes.append(
            {
                "crime_head": label,
                "record_type": record_type,
                **{
                    f"cases_{year}": _parse_number(value)
                    for year, value in zip(expected_years, values)
                },
            }
        )
    return states, crimes


def parse_ncrb_pdf(pdf_bytes: bytes) -> dict[str, dict[str, Any]]:
    """Extract Table 9A.1 2022–24 counts and 2024 demographic/rate columns."""
    reader = PdfReader(BytesIO(pdf_bytes))
    if len(reader.pages) != 1:
        raise ValueError(f"Expected the one-page Table 9A.1 PDF, found {len(reader.pages)} pages.")
    text = reader.pages[0].extract_text() or ""
    if "TABLE 9A.1" not in text or "Cyber Crimes (State/UT-wise) - 2022-2024" not in text:
        raise ValueError("Downloaded PDF is not the expected NCRB Table 9A.1.")

    numeric = r"(?:\d+(?:\.\d+)?|-)"
    entity_pattern = re.compile(
        rf"^\s*(\d{{1,2}})\s+(.+?)\s+(\d+)\s+(\d+)\s+(\d+)\s+"
        rf"(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+({numeric})\s*$"
    )
    total_pattern = re.compile(
        rf"^\s*(TOTAL STATE\(S\)|TOTAL UT\(S\)|TOTAL ALL INDIA)\s+"
        rf"(\d+)\s+(\d+)\s+(\d+)\s+(\d+(?:\.\d+)?)\s+"
        rf"(\d+(?:\.\d+)?)\s+({numeric})\s*$"
    )
    results: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        entity_match = entity_pattern.fullmatch(line)
        total_match = total_pattern.fullmatch(line)
        if entity_match:
            serial, label, case_2022, case_2023, case_2024, population, rate, charge_rate = (
                entity_match.groups()
            )
            key = " ".join(label.split())
            results[key] = {
                "cases_2022": int(case_2022),
                "cases_2023": int(case_2023),
                "cases_2024": int(case_2024),
                "population_2024_lakhs": float(population),
                "crime_rate_2024_per_lakh": float(rate),
                "chargesheeting_rate_2024": _parse_number(charge_rate, integer=False),
                "serial": int(serial),
            }
        elif total_match:
            label, case_2022, case_2023, case_2024, population, rate, charge_rate = (
                total_match.groups()
            )
            results[PDF_TOTAL_LABELS[label]] = {
                "cases_2022": int(case_2022),
                "cases_2023": int(case_2023),
                "cases_2024": int(case_2024),
                "population_2024_lakhs": float(population),
                "crime_rate_2024_per_lakh": float(rate),
                "chargesheeting_rate_2024": _parse_number(charge_rate, integer=False),
            }
    if len([row for row in results.values() if "serial" in row]) != 36:
        raise ValueError("NCRB PDF extraction did not find all 36 State/UT rows.")
    if not all(label in results for label in TOTAL_LABELS):
        raise ValueError("NCRB PDF extraction did not find all three official total rows.")
    return results


def _require_equal(actual: Any, expected: Any, description: str) -> None:
    if actual != expected:
        raise ValueError(f"Official source discrepancy for {description}: {actual!r} != {expected!r}")


def validate_official_tables(
    states: list[dict[str, Any]],
    crimes: list[dict[str, Any]],
    pdf_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Fail closed on mismatched counts, entities, totals, or duplicated labels."""
    state_entities = [row for row in states if row["region_type"] in {"State", "Union Territory"}]
    state_names = [row["state_ut"] for row in state_entities]
    _require_equal(len(state_entities), 36, "number of State/UT records")
    _require_equal(len(set(state_names)), 36, "unique State/UT names")
    _require_equal(sum(row["region_type"] == "State" for row in state_entities), 28, "State count")
    _require_equal(
        sum(row["region_type"] == "Union Territory" for row in state_entities),
        8,
        "Union Territory count",
    )
    state_by_label = {row["state_ut"]: row for row in states}
    _require_equal(len(state_by_label), len(states), "duplicate state/subtotal labels")

    pdf_entities = {
        label: row for label, row in pdf_metrics.items() if "serial" in row
    }
    _require_equal(set(state_names), set(pdf_entities), "PDF versus PIB State/UT coverage")

    for year in range(2022, 2025):
        column = f"cases_{year}"
        for label in state_names:
            _require_equal(
                state_by_label[label][column],
                pdf_entities[label][column],
                f"{label} {year} cases (PIB vs NCRB PDF)",
            )
        for total_label in TOTAL_LABELS:
            _require_equal(
                state_by_label[total_label][column],
                pdf_metrics[total_label][column],
                f"{total_label} {year} cases (PIB vs NCRB PDF)",
            )

    annual_totals: dict[str, dict[str, int]] = {}
    for year in range(2020, 2025):
        column = f"cases_{year}"
        if any(pd.isna(row[column]) for row in state_entities):
            raise ValueError(f"Missing State/UT case values for {year}; cannot validate totals.")
        state_sum = sum(
            int(row[column]) for row in state_entities if row["region_type"] == "State"
        )
        ut_sum = sum(
            int(row[column]) for row in state_entities if row["region_type"] == "Union Territory"
        )
        state_total = int(state_by_label["TOTAL STATE(S)"][column])
        ut_total = int(state_by_label["TOTAL UT(S)"][column])
        all_india = int(state_by_label["TOTAL (ALL INDIA)"][column])
        _require_equal(state_sum, state_total, f"{year} State subtotal")
        _require_equal(ut_sum, ut_total, f"{year} Union Territory subtotal")
        _require_equal(state_total + ut_total, all_india, f"{year} All India total")
        annual_totals[str(year)] = {
            "states": state_total,
            "union_territories": ut_total,
            "all_india": all_india,
        }

    crime_by_label = {row["crime_head"]: row for row in crimes}
    _require_equal(len(crime_by_label), len(crimes), "duplicate crime-head labels")
    _require_equal(
        sum(row["record_type"] == "Crime head" for row in crimes),
        31,
        "crime-head row count",
    )
    for year in range(2020, 2025):
        column = f"cases_{year}"
        grand_total = int(crime_by_label["Total Cyber Crimes (A+B+C)"][column])
        _require_equal(
            grand_total,
            int(state_by_label["TOTAL (ALL INDIA)"][column]),
            f"{year} crime-head grand total vs State/UT All India total",
        )
        section_sum = sum(
            int(row[column]) for row in crimes if row["record_type"] == "Section subtotal"
        )
        _require_equal(section_sum, grand_total, f"{year} section subtotals vs all India total")

    detail_rows = [row for row in crimes if row["record_type"] == "Crime head"]
    for section, start, end in (("A", 1, 11), ("B", 12, 26), ("C", 27, 31)):
        category_rows = detail_rows[start - 1 : end]
        expected_total = crime_by_label[
            {"A": "Total Offences under I.T. Act",
             "B": "Total Offences under IPC/BNS",
             "C": "Total Offences under SLL"}[section]
        ]
        if not any(pd.isna(row["cases_2024"]) for row in category_rows):
            _require_equal(
                sum(int(row["cases_2024"]) for row in category_rows),
                int(expected_total["cases_2024"]),
                f"2024 detail rows for Annexure-II section {section}",
            )

    for label, metrics in pdf_metrics.items():
        if label not in state_by_label:
            raise ValueError(f"NCRB PDF row {label!r} has no matching PIB state/total label.")
        if pd.isna(metrics["population_2024_lakhs"]):
            raise ValueError(f"Missing official 2024 population for {label}.")
        cases = int(state_by_label[label]["cases_2024"])
        population = metrics["population_2024_lakhs"]
        reported_rate = metrics["crime_rate_2024_per_lakh"]
        # Both PDF columns are rounded to one decimal. Validate whether their
        # rounding intervals overlap instead of treating rounded population as exact.
        rate_low = cases / (population + 0.05)
        rate_high = cases / (population - 0.05)
        reported_low = reported_rate - 0.05
        reported_high = reported_rate + 0.05
        if rate_high < reported_low - 1e-9 or rate_low >= reported_high + 1e-9:
            raise ValueError(
                f"2024 crime rate does not match reported population and cases for {label}: "
                f"implied interval [{rate_low:.3f}, {rate_high:.3f}], "
                f"reported {reported_rate:.1f}"
            )

    return {
        "state_count": 28,
        "ut_count": 8,
        "state_ut_count": 36,
        "crime_head_count": 31,
        "annual_totals": annual_totals,
        "chargesheeting_missing": sorted(
            label
            for label, metrics in pdf_metrics.items()
            if "serial" in metrics and pd.isna(metrics["chargesheeting_rate_2024"])
        ),
        "crime_detail_dashes": sum(
            pd.isna(row[column]) for row in detail_rows for column in YEAR_COLUMNS
        ),
    }


def _build_state_table(
    states: list[dict[str, Any]], pdf_metrics: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    rows = []
    for row in states:
        metrics = pdf_metrics.get(row["state_ut"])
        rows.append(
            {
                **row,
                "population_2024_lakhs": (
                    metrics["population_2024_lakhs"] if metrics else pd.NA
                ),
                "crime_rate_2024_per_lakh": (
                    metrics["crime_rate_2024_per_lakh"] if metrics else pd.NA
                ),
                "chargesheeting_rate_2024": (
                    metrics["chargesheeting_rate_2024"] if metrics else pd.NA
                ),
            }
        )
    frame = pd.DataFrame(rows, columns=STATE_COLUMNS)
    for column in YEAR_COLUMNS:
        frame[column] = pd.array(frame[column], dtype="Int64")
    for column in (
        "population_2024_lakhs",
        "crime_rate_2024_per_lakh",
        "chargesheeting_rate_2024",
    ):
        frame[column] = pd.array(frame[column], dtype="Float64")
    return frame


def _build_crime_table(crimes: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(crimes, columns=CRIME_COLUMNS)
    for column in YEAR_COLUMNS:
        frame[column] = pd.array(frame[column], dtype="Int64")
    return frame


def _build_financial_table() -> pd.DataFrame:
    frame = pd.DataFrame(FINANCIAL_METRICS)
    frame["source_url"] = PIB_RELEASE_URL
    for column in ("period_start_year", "period_end_year"):
        frame[column] = pd.array(frame[column], dtype="Int64")
    return frame


def acquire_and_write() -> dict[str, Any]:
    """Fetch official sources, validate fully, then write datasets and source PDF."""
    html_bytes = _download(PIB_RELEASE_URL)
    pdf_bytes = _download(NCRB_TABLE_URL)
    html = html_bytes.decode("utf-8", errors="replace")
    states, crimes = parse_pib_release(html)
    pdf_metrics = parse_ncrb_pdf(pdf_bytes)
    results = validate_official_tables(states, crimes, pdf_metrics)

    state_frame = _build_state_table(states, pdf_metrics)
    crime_frame = _build_crime_table(crimes)
    financial_frame = _build_financial_table()

    # All source comparisons pass before any deliverable is written.
    OFFICIAL_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OFFICIAL_DIR / "ncrb_table_9a1_source.pdf"
    pdf_path.write_bytes(pdf_bytes)
    state_frame.to_csv(OFFICIAL_DIR / "ncrb_state_wise_2020_2024.csv", index=False)
    crime_frame.to_csv(OFFICIAL_DIR / "ncrb_crime_heads_2020_2024.csv", index=False)
    financial_frame.to_csv(
        OFFICIAL_DIR / "i4c_financial_fraud_aggregates.csv", index=False
    )
    return results


if __name__ == "__main__":
    validation = acquire_and_write()
    print("Official source validation passed.")
    print(validation)
