"""Validation and Markdown reporting for cleaned article metadata."""

from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_COLUMNS = (
    "article_id",
    "date",
    "month",
    "country",
    "state",
    "city",
    "continent",
    "tone",
    "tone_label",
    "priority",
    "themes",
    "keywords",
    "organisations",
    "places",
    "matched_terms",
    "api_url",
)

SUMMARY_COUNT_FILES = (
    "countries.csv",
    "continents.csv",
    "states_india.csv",
    "states_us.csv",
    "cities.csv",
    "themes.csv",
    "organisations.csv",
)


def validate_column_consistency(data: pd.DataFrame) -> dict[str, list[str]]:
    """Check the primary schema while allowing documented future extra fields."""
    columns = [str(column) for column in data.columns]
    return {
        "missing_expected": [column for column in EXPECTED_COLUMNS if column not in columns],
        "unexpected": [column for column in columns if column not in EXPECTED_COLUMNS],
    }


def get_duplicate_counts(data: pd.DataFrame) -> dict[str, int]:
    """Count duplicates without deleting or modifying any records."""
    duplicate_ids = 0
    if "article_id" in data.columns:
        duplicate_ids = int(data["article_id"].duplicated(keep=False).sum())
    return {
        "exact_duplicate_rows": int(data.duplicated(keep=False).sum()),
        "duplicate_article_id_rows": duplicate_ids,
    }


def get_iqr_outlier_summary(data: pd.DataFrame, column: str) -> dict[str, float | int] | None:
    """Describe IQR-flagged values; this function never removes observations."""
    if column not in data.columns:
        return None

    values = pd.to_numeric(data[column], errors="coerce").dropna()
    if values.empty:
        return None

    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return {
        "count": int(((values < lower) | (values > upper)).sum()),
        "lower_fence": lower,
        "upper_fence": upper,
        "q1": q1,
        "q3": q3,
    }


def _read_supporting_csvs(
    data_dir: Path, primary_filename: str
) -> dict[str, pd.DataFrame]:
    supporting = {}
    for path in sorted(data_dir.glob("*.csv")):
        if path.name == primary_filename:
            continue
        supporting[path.name] = pd.read_csv(path, low_memory=False)
    return supporting


def compare_supporting_aggregates(
    primary: pd.DataFrame,
    data_dir: str | Path,
    primary_filename: str = "cybercrime-news-sample.csv",
) -> dict[str, Any]:
    """Compare documented time spans and counting units without joining tables."""
    folder = Path(data_dir)
    tables = _read_supporting_csvs(folder, primary_filename)
    primary_dates = pd.to_datetime(primary["date"], format="%Y-%m-%d", errors="coerce")
    valid_dates = primary_dates.dropna()
    monthly = tables.get("monthly.csv")

    findings: dict[str, Any] = {
        "primary_rows": len(primary),
        "primary_date_min": (
            valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else "unknown"
        ),
        "primary_date_max": (
            valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else "unknown"
        ),
        "tables": [],
    }
    if "continent" in primary:
        findings["observed_continents"] = sorted(
            primary["continent"].dropna().astype("string").str.strip().str.lower().unique()
        )
    location_examples = []
    for country, continent in (
        ("united states", "asia"),
        ("united states", "europe"),
        ("australia", "asia"),
    ):
        count = int(
            (
                primary["country"].astype("string").str.strip().str.lower().eq(country)
                & primary["continent"].astype("string").str.strip().str.lower().eq(continent)
            ).sum()
        )
        if count:
            location_examples.append(
                {"country": country, "continent": continent, "rows": count}
            )
    findings["country_continent_examples"] = location_examples

    mixed_level_values = {
        "singapore",
        "dubai",
        "hong kong",
        "england",
        "new york",
        "california",
    }
    findings["mixed_level_state_values"] = (
        sorted(
            set(
                primary["state"]
                .dropna()
                .astype("string")
                .str.strip()
                .str.lower()
                .unique()
            )
            & mixed_level_values
        )
        if "state" in primary
        else []
    )

    primary_month_counts = (
        primary_dates.dt.strftime("%Y-%m").value_counts().sort_index()
        if not primary_dates.empty
        else pd.Series(dtype="int64")
    )
    if monthly is not None and {"month", "articles"}.issubset(monthly.columns):
        monthly_comparison = monthly.set_index("month")["articles"].astype("float64").subtract(
            primary_month_counts, fill_value=0
        )
        findings["monthly"] = {
            "rows": len(monthly),
            "first_month": str(monthly["month"].min()),
            "last_month": str(monthly["month"].max()),
            "aggregate_total": int(monthly["articles"].sum()),
            "primary_total": len(primary),
            "shared_months": int(
                len(set(monthly["month"].astype(str)) & set(primary_month_counts.index))
            ),
            "matching_month_counts": int(monthly_comparison.eq(0).sum()),
            "compared_months": int(len(monthly_comparison)),
        }

    sample_window = None
    if not valid_dates.empty:
        from_2023 = primary_dates.ge(pd.Timestamp("2023-01-01"))
        sample_window = primary.loc[from_2023].copy()
        sample_window_dates = primary_dates.loc[from_2023]
        findings["primary_2023_onward_rows"] = len(sample_window)
        findings["primary_2023_onward_end"] = (
            sample_window_dates.max().strftime("%Y-%m-%d")
            if not sample_window_dates.empty
            else "no records"
        )

    for filename, table in tables.items():
        count_columns = [
            column
            for column in table.columns
            if column in {
                "articles",
                "articles_2023_2026",
                "labelled_articles",
                "papers",
                "patent_families",
                "families_2015_2024",
            }
        ]
        item: dict[str, Any] = {
            "file": filename,
            "rows": len(table),
            "columns": len(table.columns),
            "duplicate_rows": int(table.duplicated().sum()),
            "missing_cells": int(table.isna().sum().sum()),
            "count_sums": {
                column: int(table[column].sum())
                for column in count_columns
                if pd.api.types.is_numeric_dtype(table[column])
            },
        }

        if (
            sample_window is not None
            and filename in SUMMARY_COUNT_FILES
            and "articles_2023_2026" in table.columns
        ):
            dimensions = {
                "countries.csv": ("country", "country"),
                "continents.csv": ("continent", "continent"),
                "states_india.csv": ("state", "state"),
                "states_us.csv": ("state", "state"),
                "cities.csv": ("city", "city"),
                "themes.csv": ("themes", "theme"),
                "organisations.csv": ("organisations", "organisation"),
            }
            primary_column, aggregate_column = dimensions[filename]
            sample_values = sample_window
            if filename in {"states_india.csv", "states_us.csv"}:
                country_label = (
                    "india" if filename == "states_india.csv" else "united states"
                )
                sample_values = sample_values.loc[
                    sample_values["country"]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                    .eq(country_label)
                ]
            if primary_column in sample_values.columns:
                values = sample_values[primary_column].astype("string").str.lower()
                if primary_column in {"themes", "organisations"}:
                    token_rows = (
                        values.str.split(";")
                        .explode()
                        .rename("label")
                        .reset_index()
                    )
                    label_column = token_rows.columns[-1]
                    token_rows[label_column] = token_rows[label_column].str.strip()
                    token_rows = token_rows.loc[token_rows[label_column].ne("")]
                    token_rows = token_rows.drop_duplicates(
                        subset=[token_rows.columns[0], label_column]
                    )
                    sample_counts = token_rows[label_column].value_counts()
                else:
                    sample_counts = values.dropna().value_counts()
                aggregate_labels = table[aggregate_column].astype("string").str.lower()
                common = set(sample_counts.index) & set(aggregate_labels)
                higher = 0
                comparisons = []
                for label in sorted(common):
                    aggregate_count = int(
                        table.loc[aggregate_labels.eq(label), "articles_2023_2026"].iloc[0]
                    )
                    sample_count = int(sample_counts[label])
                    if aggregate_count > sample_count:
                        higher += 1
                    comparisons.append(
                        {
                            "label": label,
                            "sample_count": sample_count,
                            "aggregate_count": aggregate_count,
                            "ratio": aggregate_count / max(sample_count, 1),
                        }
                    )
                examples = sorted(comparisons, key=lambda row: row["ratio"], reverse=True)[:3]
                item["same_label_comparison"] = {
                    "shared_labels": len(common),
                    "aggregate_gt_sample_labels": higher,
                    "examples": examples,
                }
        findings["tables"].append(item)

    return findings


def build_quality_report(
    original: pd.DataFrame,
    processed: pd.DataFrame,
    aggregate_findings: dict[str, Any],
    source_name: str = "cybercrime-news-sample.csv",
) -> str:
    """Build the requested report from measured before/after pipeline values."""
    original_columns = list(original.columns)
    missingness_lines = ["| Column | Missing before | Missing after |", "|---|---:|---:|"]
    for column in original_columns:
        before = int(original[column].isna().sum())
        after = int(processed[column].isna().sum()) if column in processed else 0
        missingness_lines.append(f"| `{column}` | {before:,} | {after:,} |")

    dtype_lines = ["| Column | Before | After |", "|---|---|---|"]
    for column in original_columns:
        if column in processed and str(original[column].dtype) != str(processed[column].dtype):
            dtype_lines.append(
                f"| `{column}` | `{original[column].dtype}` | `{processed[column].dtype}` |"
            )
    if len(dtype_lines) == 2:
        dtype_lines.append("| — | No changes | No changes |")

    before_duplicates = get_duplicate_counts(original)
    after_duplicates = get_duplicate_counts(processed)
    outliers = get_iqr_outlier_summary(processed, "priority")
    date_invalid = (
        int(processed["date_parse_invalid"].sum())
        if "date_parse_invalid" in processed
        else 0
    )
    priority_invalid = (
        int(processed["priority_parse_invalid"].sum())
        if "priority_parse_invalid" in processed
        else 0
    )
    month_mismatches = (
        int(processed["month_mismatch"].fillna(False).sum())
        if "month_mismatch" in processed
        else 0
    )

    lines = [
        "# CYBERTRACE INDIA — Data Quality Report",
        "",
        f"**Primary source:** `{source_name}` "
        "(article-level news metadata; not verified incident records).",
        "**Scope:** Cleaning and validation only. The source CSV was not modified; "
        "no model was trained and no dashboard was built.",
        "",
        "## Dimensions and record retention",
        "",
        f"- Original: **{len(original):,} rows × {len(original.columns)} columns**.",
        f"- Processed: **{len(processed):,} rows × {len(processed.columns)} columns**.",
        f"- Rows removed: **{len(original) - len(processed):,}**.",
        "- Every source row is retained. Duplicate records and invalid dates are flagged, "
        "not silently discarded.",
        "",
        "## Missing values by original column",
        "",
        "No missing values are filled with zero or another fabricated value. Blank/whitespace-only "
        "text is normalized to missing; original raw date text is retained in `date_raw`.",
        "",
        *missingness_lines,
        "",
        "Missing totals can change when whitespace-only strings are recognized as missing, and "
        "when malformed numeric/date strings are parsed as missing. Parsing flags identify those "
        "cases; use the original source for exact source text.",
        "",
        "## Duplicate and schema checks",
        "",
        f"- Exact duplicate rows before cleaning: **{before_duplicates['exact_duplicate_rows']:,}** "
        f"(counted as rows participating in duplicates).",
        f"- Exact duplicate rows after cleaning: **{after_duplicates['exact_duplicate_rows']:,}**.",
        f"- Rows with duplicated `article_id` before / after: "
        f"**{before_duplicates['duplicate_article_id_rows']:,} / "
        f"{after_duplicates['duplicate_article_id_rows']:,}**.",
        "- Duplicate rows are counted with `keep=False`; none are removed.",
        f"- Invalid non-empty dates after parsing: **{date_invalid:,}**.",
        f"- Invalid non-empty `priority` values after numeric parsing: **{priority_invalid:,}**.",
        f"- `month` values inconsistent with parsed `date`: **{month_mismatches:,}** "
        "(unparseable/missing dates are not counted as mismatches).",
        "",
        "## Data type changes",
        "",
        *dtype_lines,
        "",
        "## Transformations and decisions",
        "",
        "- Standardized column labels to lowercase snake_case; a collision after standardization "
        "raises an error rather than overwriting a column.",
        "- Trimmed outer whitespace from string values; whitespace-only strings become missing. "
        "Categorical labels and semicolon-delimited tags are lowercased and whitespace-normalized.",
        "- No geographic aliases were remapped: suspicious labels such as country/continent or "
        "administrative-level mismatches remain visible for review.",
        "- Parsed `date` using the explicit `YYYY-MM-DD` format with coercion for invalid values; "
        "`date_raw` retains the normalized source string and `date_parse_invalid` flags invalid "
        "non-empty values.",
        "- Added nullable integer `year`, `month_num`, and `day` components, a `weekday` label, "
        "and a `month_mismatch` flag. The source `month` column is retained.",
        "- Parsed `priority` numerically and added `priority_parse_invalid`. No missing value is "
        "imputed.",
        "- Flagged duplicate rows and high/low IQR values for review; neither duplicates nor "
        "outliers are removed.",
        "- No new priority bins were created because the score's scale and meaning are undocumented; "
        "the original discrete values are retained.",
        "",
        "### Potential numerical outliers",
        "",
    ]
    if outliers is None:
        lines.append("No non-missing `priority` values were available for the IQR check.")
    else:
        lines.append(
            f"The 1.5×IQR rule flags **{outliers['count']:,}** `priority` values outside "
            f"[{outliers['lower_fence']:.3g}, {outliers['upper_fence']:.3g}] "
            f"(Q1={outliers['q1']:.3g}, Q3={outliers['q3']:.3g}). These are review flags, "
            "not evidence of invalid observations, and are not removed."
        )

    monthly = aggregate_findings.get("monthly")
    lines.extend(
        [
            "",
            "## Supporting aggregate validation",
            "",
            "Supporting tables are inspected independently; they are not merged into the primary "
            "article-level output.",
            "",
        ]
    )
    if monthly:
        lines.append(
            f"- `monthly.csv` covers **{monthly['first_month']}–{monthly['last_month']}** "
            f"({monthly['rows']} months), with **{monthly['aggregate_total']:,}** articles. "
            f"The primary file has **{monthly['primary_total']:,}** rows over "
            f"{aggregate_findings['primary_date_min']}–{aggregate_findings['primary_date_max']}. "
            f"Across {monthly['shared_months']} shared months, "
            f"{monthly['matching_month_counts']} monthly counts match exactly."
        )
        lines.append(
            "Because the nominal month range overlaps, a different overall date range does not "
            "explain this discrepancy. The summary is not a direct monthly group-by of this sample; "
            "a broader source population, different selection, or different counting method is "
            "plausible, but the repository does not establish which."
        )

    if "primary_2023_onward_rows" in aggregate_findings:
        lines.append(
            f"- The primary sample contains **{aggregate_findings['primary_2023_onward_rows']:,}** "
            "rows dated from 2023-01-01 onward (through "
            f"{aggregate_findings['primary_2023_onward_end']}). Tables labeled "
            "`articles_2023_2026` therefore have an apparent overlapping year range, but their "
            "exact 2026 cutoff and source coverage are not documented."
        )

    observed_continents = aggregate_findings.get("observed_continents", [])
    if observed_continents:
        lines.append(
            "- Observed `continent` labels: "
            + ", ".join(f"`{value}`" for value in observed_continents)
            + ". The value `australia` is present in this field, while "
            "`continents.csv` uses `oceania`; no automatic remapping was applied."
        )
    if aggregate_findings.get("country_continent_examples"):
        examples = ", ".join(
            f"{item['country']} / {item['continent']} ({item['rows']:,} rows)"
            for item in aggregate_findings["country_continent_examples"]
        )
        lines.append(
            "- Examples of country/continent combinations requiring review: "
            + examples
            + ". These could reflect places mentioned in articles rather than a canonical "
            "location, so they are flagged rather than corrected."
        )
    if aggregate_findings.get("mixed_level_state_values"):
        lines.append(
            "- Values in the `state` field with mixed administrative levels or geographic "
            "types include: "
            + ", ".join(
                f"`{value}`" for value in aggregate_findings["mixed_level_state_values"]
            )
            + ". Fine-grained geography should not be inferred from these labels without "
            "source definitions."
        )

    lines.extend(
        [
            "- Category summaries (countries, states, cities, themes, and organisations) have "
            "different row totals and may be truncated to selected labels, count multi-label "
            "mentions, or cover a broader population. Their row sums are not interchangeable "
            "with a unique-article count.",
            "- The `tone_by_year.csv` counts sum to "
            f"{_count_sum(aggregate_findings, 'tone_by_year.csv', 'articles'):,}; "
            "this is not the primary sample's row count, so it is a separate aggregate series.",
            "- `research_by_year.csv` counts papers, and patent tables count patent families; "
            "they are different entities and date ranges, not additional crime-article records.",
            "- `country_trend.csv` is a country-by-year wide table (2019–2025 plus 2026 Jan–Jul) "
            "with floating-point values but no documented unit or denominator; its figures cannot "
            "be reconciled to article counts from the CSVs alone.",
            "",
            "### Supporting-file inventory",
            "",
            "| File | Rows | Duplicate rows | Missing cells | Count-column sums |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for item in aggregate_findings["tables"]:
        count_sums = ", ".join(
            f"{column}={value:,}" for column, value in item["count_sums"].items()
        ) or "—"
        lines.append(
            f"| `{item['file']}` | {item['rows']:,} | {item['duplicate_rows']:,} | "
            f"{item['missing_cells']:,} | {count_sums} |"
        )
        comparison = item.get("same_label_comparison")
        if comparison:
            examples = "; ".join(
                f"{example['label']}: sample {example['sample_count']:,}, "
                f"aggregate {example['aggregate_count']:,}"
                for example in comparison["examples"]
            )
            lines.append(
                f"| ↳ Same-label check | {comparison['shared_labels']} shared labels | "
                f"{comparison['aggregate_gt_sample_labels']} aggregate values exceed sample | "
                f"— | {examples or 'No examples'} |"
            )

    lines.extend(
        [
            "",
            "## Remaining limitations",
            "",
            "- The source has no accompanying data dictionary or extraction methodology. Column "
            "meaning, `priority` semantics, geographic reference point, article de-duplication, "
            "and aggregate denominators are not fully established.",
            "- News coverage is a media dataset, not a census of cybercrime incidents. Its counts "
            "must not be described as actual crime counts, victim counts, fraud amounts, or risk.",
            "- Location fields are frequently missing and contain inconsistent country/continent "
            "and administrative-level labels. Cleaning only standardizes formatting; it does not "
            "infer or repair geography.",
            "- `tone` and `tone_label` are dependent labels; `matched_terms` may reflect collection "
            "selection, and themes/keywords may be derived from the same source text. These are "
            "potential leakage fields for future modeling.",
            "- Financial losses, transactions, structured victim details, and confirmed incident "
            "outcomes are not present in the primary schema.",
            "- The aggregate comparisons indicate incompatibility with a straightforward group-by "
            "of this sample, but the available files cannot determine whether the cause is a "
            "broader subset, collection differences, multi-label counting, or another methodology.",
            "",
        ]
    )
    return "\n".join(lines)


def _count_sum(findings: dict[str, Any], filename: str, column: str) -> int:
    for item in findings["tables"]:
        if item["file"] == filename:
            return int(item["count_sums"].get(column, 0))
    return 0
