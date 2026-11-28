"""Run the reproducible, source-separated CYBERTRACE INDIA EDA pipeline."""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import load_dataset
from src.data_validator import validate_column_consistency
from src.eda._common import category_frequency, safe_stem, write_table
from src.eda.bivariate import analyze_bivariate
from src.eda.data_quality import profile_data_quality, save_quality_visualizations
from src.eda.geographical import analyze_news_geography, analyze_ncrb_geography
from src.eda.i4c_analysis import analyze_i4c_aggregates
from src.eda.multivariate import analyze_multivariate
from src.eda.ncrb_analysis import analyze_ncrb_sources
from src.eda.overview import build_dataset_overview
from src.eda.statistical_summary import summarize_numeric
from src.eda.text_analysis import analyze_text
from src.eda.time_series import (
    analyze_article_time_series,
    analyze_ncrb_time_series,
    analyze_supporting_time_series,
)
from src.eda.univariate import analyze_univariate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "figures" / "eda"

DATASET_KINDS = {
    "cybercrime_cleaned.csv": "news_articles",
    "cybercrime-news-sample.csv": "news_articles",
    "ncrb_state_wise_2020_2024.csv": "ncrb_state",
    "ncrb_crime_heads_2020_2024.csv": "ncrb_crime_head",
    "i4c_financial_fraud_aggregates.csv": "i4c",
}


def _read_csv(path: Path) -> pd.DataFrame:
    if path.name in {"cybercrime_cleaned.csv", "cybercrime-news-sample.csv"}:
        frame = load_dataset(path)
    elif path.name == "i4c_financial_fraud_aggregates.csv":
        frame = pd.read_csv(path, dtype={"value": "string"}, low_memory=False)
        for column in ("period_start_year", "period_end_year"):
            if column in frame:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    else:
        frame = pd.read_csv(path, low_memory=False)

    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], format="mixed", errors="coerce")
    return frame


def _flatten_profiles(
    overviews: dict[str, dict[str, Any]],
    qualities: dict[str, dict[str, Any]],
) -> tuple[
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
    pd.DataFrame,
]:
    dataset_rows = []
    column_rows = []
    quality_rows = []
    missing_rows = []
    formatting_rows = []
    outlier_rows = []
    for name, overview in overviews.items():
        dataset_rows.append(
            {
                "dataset": name,
                "dataset_kind": overview["dataset_kind"],
                "rows": overview["rows"],
                "columns": overview["columns"],
                "memory_usage_bytes": overview["memory_usage_bytes"],
                "observation_unit": overview["observation_unit"],
                "interpretation_note": overview["interpretation_note"],
            }
        )
        for column in overview["columns_profile"]:
            column_rows.append({"dataset": name, **column})
        quality = qualities[name]
        quality_rows.append(
            {
                key: value
                for key, value in quality.items()
                if key not in {"missingness", "categorical_formatting", "outliers"}
            }
        )
        missing_rows.extend(
            {"dataset": name, **row}
            for row in quality["missingness"].to_dict(orient="records")
        )
        formatting_rows.extend(
            {"dataset": name, **row}
            for row in quality["categorical_formatting"].to_dict(orient="records")
        )
        outlier_rows.extend(
            {"dataset": name, **row} for row in quality["outliers"]
        )
    return (
        pd.DataFrame(dataset_rows),
        pd.DataFrame(column_rows),
        pd.DataFrame(quality_rows),
        pd.DataFrame(missing_rows),
        pd.DataFrame(formatting_rows),
    ), pd.DataFrame(outlier_rows)


def _format_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    """Render a compact Markdown table without requiring optional tabulate."""
    if frame.empty:
        return "_No applicable observations._"
    selected = frame[columns] if columns else frame
    headers = [str(column) for column in selected.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in selected.itertuples(index=False, name=None):
        rendered = []
        for value in row:
            if pd.isna(value):
                rendered.append("—")
            elif isinstance(value, float):
                rendered.append(f"{value:,.3f}".rstrip("0").rstrip("."))
            else:
                rendered.append(str(value).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def _build_report(
    dataset_overview: pd.DataFrame,
    column_profiles: pd.DataFrame,
    quality_summary: pd.DataFrame,
    missingness: pd.DataFrame,
    outlier_flags: pd.DataFrame,
    article_data: pd.DataFrame,
    article_time: dict[str, Any],
    ncrb_time: dict[str, Any],
    i4c_data: pd.DataFrame,
    text_results: dict[str, Any],
    tables_dir: Path,
    figures_dir: Path,
) -> str:
    news_quality = quality_summary.loc[
        quality_summary["dataset"].eq("data/processed/cybercrime_cleaned.csv")
    ]
    primary_missing = missingness.loc[
        missingness["dataset"].eq("data/processed/cybercrime_cleaned.csv")
    ].sort_values("missing_pct", ascending=False)
    high_cardinality = column_profiles.loc[column_profiles["high_cardinality"]]
    date_values = pd.to_datetime(article_data["date"], errors="coerce").dropna()
    date_range = (
        f"{date_values.min():%Y-%m-%d} to {date_values.max():%Y-%m-%d}"
        if not date_values.empty
        else "unavailable"
    )
    tone_note = text_results["text_scope_note"]
    all_india = ncrb_time["all_india_trend"]
    state_rank = ncrb_time["state_rank_2024"].head(5)
    crime_composition = ncrb_time["crime_head_composition_2024"].head(5)
    i4c_display = i4c_data[
        [
            "period_start_year",
            "period_end_year",
            "as_of_date",
            "measure",
            "value",
            "value_unit",
            "qualifier",
        ]
    ].copy()
    figures = sorted(path.name for path in figures_dir.glob("*.png"))

    article_time_table = article_time.get("yearly")
    article_year_table = (
        article_time_table
        if isinstance(article_time_table, pd.DataFrame)
        else pd.DataFrame()
    )
    quality_record = news_quality.iloc[0].to_dict() if not news_quality.empty else {}
    priority_outlier = (
        outlier_flags.loc[
            outlier_flags["dataset"].eq("data/processed/cybercrime_cleaned.csv")
            & outlier_flags["column"].eq("priority")
        ]
        if {"dataset", "column"}.issubset(outlier_flags.columns)
        else pd.DataFrame()
    )
    summary = [
        "# CYBERTRACE INDIA — Exploratory Data Analysis",
        "",
        "## Scope and interpretation",
        "",
        "This report profiles each CSV as an independent source. It does not join source populations, "
        "create record-level matches, or treat counts with different units as interchangeable.",
        "",
        "- **News sample:** one row is an article metadata record. Article volume measures media coverage, "
        "not cybercrime incidence, complaints, victims, or transactions.",
        "- **NCRB:** counts are registered cases under the official scope, not individual complaints "
        "or transactions. Jurisdiction rankings are descriptive, not risk rankings.",
        "- **I4C/NCRP/CFCFRMS:** each value retains its reported qualifier, unit, source system, and "
        "period/as-of date; multi-year values are not annualized.",
        "- Existing figures in `figures/` were not overwritten. New figures are written to `figures/eda/`.",
        "",
        "## Dataset inventory",
        "",
        _format_table(
            dataset_overview,
            [
                "dataset",
                "rows",
                "columns",
                "memory_usage_bytes",
                "observation_unit",
            ],
        ),
        "",
        f"Full dataset and column profiles: [`{(tables_dir / 'dataset_overview.csv').name}`]"
        "(tables/dataset_overview.csv) and "
        f"[`{(tables_dir / 'column_profiles.csv').name}`](tables/column_profiles.csv).",
        "These tables include observed dtypes, measurement-scale labels where defensible, "
        "unique values, missingness, and high-cardinality flags. The flag is a heuristic for "
        "categorical/identifier fields (at least 500 distinct values, or at least 50 values "
        "covering half the rows); it is not applied to numeric measurements.",
        "",
        "## Primary news sample",
        "",
        f"- Processed table dimensions: **{len(article_data):,} rows × {len(article_data.columns)} columns**.",
        f"- Valid article dates span **{date_range}**.",
        f"- Unique article IDs: **{int(article_data['article_id'].nunique(dropna=True)):,}**.",
        f"- Exact duplicate rows: **{int(quality_record.get('exact_duplicate_rows_keep_all', 0)):,}**; "
        f"duplicate article-ID rows: **{int(quality_record.get('duplicate_id_rows_keep_all', 0)):,}**.",
        f"- Invalid non-empty dates: **{int(quality_record.get('invalid_nonempty_dates', 0)):,}**; "
        f"date/month mismatches: **{int(quality_record.get('date_month_mismatch_rows', 0)):,}**.",
        f"- Cell completeness: **{float(quality_record.get('completeness_pct', 0)):.2f}%**.",
        f"- Aggregation note: {article_time.get('note', 'No valid time series was produced.')}",
        (
            f"- `priority` IQR review: **{int(priority_outlier.iloc[0]['flagged_count']):,}** values "
            f"fall outside [{float(priority_outlier.iloc[0]['lower_fence']):g}, "
            f"{float(priority_outlier.iloc[0]['upper_fence']):g}]. This is a review flag, "
            "not a deletion rule."
            if not priority_outlier.empty
            else "- No IQR summary was available for `priority`."
        ),
        "",
        "### Missingness (highest among processed-news columns)",
        "",
        _format_table(primary_missing.head(10), ["column", "missing_count", "missing_pct"]),
        "",
        "Missing values are reported, not filled. Geographic and theme fields are sparse; "
        "an absent value is not interpreted as zero or as evidence that an event did not occur.",
        "",
        "### Univariate, bivariate, and multivariate analysis",
        "",
        "Numeric distributions are reported for the source `priority` score; its scale meaning is "
        "undocumented, so its values are not interpreted as crime severity. Tone and tone-label "
        "frequencies, unique-article tag counts, and descriptive priority-by-tone summaries are saved "
        "as separate tables.",
        "",
        "Histograms and box plots are used for the discrete `priority` score. KDE smoothing is "
        "intentionally omitted because no continuous article-level measure is documented.",
        "",
        "Spearman association between the ordinal priority score and calendar year is descriptive only. "
        "Tone and tone_label are related labels, so their crosstab is not an independent-outcome test. "
        "No causal interpretation is made. The article table has only one source numeric score, so a "
        "larger generic correlation matrix would be misleading.",
        "Numeric summaries include mean, median, mode, standard deviation, variance, minimum, "
        "quartiles, maximum, IQR, skewness, and kurtosis where defined. See "
        "[article priority summary](tables/processed_news_sample_numeric_summary.csv), "
        "[NCRB State/UT summaries](tables/ncrb_state_jurisdiction_numeric_summary.csv), "
        "[NCRB crime-head summaries](tables/ncrb_crime_head_numeric_summary.csv), and "
        "[independent supporting-table summaries](tables/supporting_dataset_numeric_summaries.csv).",
        "Tone × tone-label counts and row shares are saved in "
        "`tables/processed_news_sample_tone_by_tone_label_crosstab.csv` and "
        "`tables/processed_news_sample_tone_by_tone_label_row_share.csv`.",
        "",
        "### Time series and seasonality",
        "",
        _format_table(
            article_year_table,
            ["year", "unique_articles", "months_observed", "complete_calendar_year", "year_over_year_change_pct"],
        ),
        "",
        "Monthly counts use unique article IDs in the sample. The 12-month rolling mean and the "
        "calendar-month summaries describe the available media sample only. Partial years are marked "
        "in the output table; seasonal summaries include only complete calendar years represented "
        "in the sample.",
        "",
        "### Text and tone",
        "",
        tone_note,
        "Theme/keyword/organisation/place/matched-term fields are semicolon-separated metadata. "
        "Frequencies count each tag once per unique article. Word counts are derived from supplied "
        "theme/keyword/matched-term tags, not article prose.",
        "",
        "### News geography",
        "",
        "The `country`, `continent`, `state`, and `city` fields are treated as article metadata labels. "
        "They are not assumed to be victim, offender, incident, or police-jurisdiction locations. "
        "No map is generated from these fields.",
        "",
        "## NCRB registered-case analysis",
        "",
        f"- Jurisdictions represented: **{ncrb_time['state_count']}** State/UT rows.",
        f"- Observation window: **{min(ncrb_time['years'])}–{max(ncrb_time['years'])}** "
        f"({len(ncrb_time['years'])} annual observations); this is a short descriptive series, "
        "not a basis for long-horizon forecasting.",
        "",
        "### All India totals as published",
        "",
        _format_table(all_india, ["year", "registered_cases", "year_over_year_change_pct"]),
        "",
        "### Highest State/UT registered-case counts in 2024",
        "",
        _format_table(state_rank, ["state_ut", "region_type", "registered_cases", "rank_within_year"]),
        "",
        "These are raw registered-case counts; population size and the source's comparison caveat "
        "must be considered. Do not describe the ranking as a ranking of cybercrime risk.",
        "",
        "### Crime-head composition (2024 only)",
        "",
        _format_table(
            crime_composition,
            ["crime_head", "registered_cases", "share_of_2024_all_india_pct"],
        ),
        "",
        f"The long-format crime-head table preserves missing source cells "
        f"({ncrb_time['missing_crime_head_year_cells']} missing crime-head/year values). "
        "Composition is calculated only for 2024 when detailed rows reconcile to the published "
        "All India total; earlier years with source dashes are not treated as complete totals.",
        "",
        "## I4C financial-fraud aggregate analysis",
        "",
        _format_table(i4c_display),
        "",
        "These are separate qualified aggregate statements. No annual observations, ratios, "
        "verified-loss values, or combined financial totals are inferred. Different units and "
        "periods are not placed on a common chart scale.",
        "",
        "## Data quality, outliers, and limitations",
        "",
        "- Full per-column missingness, duplicate, date, and IQR review flags are in "
        "`tables/data_quality_summary.csv`, `tables/missingness_by_column.csv`, and "
        "`tables/outlier_review_flags.csv`.",
        "- Categorical whitespace and case-variant checks are in "
        "`tables/categorical_formatting_flags.csv`; they flag potential inconsistencies but "
        "do not normalize or overwrite labels.",
        "- IQR flags identify values for review only. They are not invalidity decisions, and no "
        "observation was removed or capped.",
        "- Keep unavailable geography and metadata missing; do not convert it to zero. Review "
        "date/month mismatches and invalid dates against the source rather than inferring a correction.",
        "- Review IQR-flagged values in context. Do not delete valid large jurisdiction counts or "
        "priority scores solely because they lie beyond a statistical fence.",
        "- Canonicalize inconsistent labels only with a documented mapping and retain the original "
        "label. Do not infer incident/victim locations from article mentions.",
        "- IDs, URLs, and other high-cardinality fields are retained for auditability but excluded "
        "from predictor-like analyses; see the high-cardinality profile.",
        "- Supporting aggregate files are profiled and summarized independently. Their counts are "
        "not reconciled or compared to the article sample by this EDA runner.",
        "- Legacy aggregate figures and datasets may have separate, incompletely documented "
        "denominators; use their own labels and provenance before interpreting them.",
        "",
        "### High-cardinality columns (first 25)",
        "",
        _format_table(
            high_cardinality.head(25),
            ["dataset", "column", "unique_non_missing", "missing_pct"],
        ),
        "",
        "## Generated figures",
        "",
    ]
    if figures:
        summary.extend(
            [f"- [`{name}`](../../figures/eda/{name})" for name in figures]
        )
    else:
        summary.append("_No figures were generated._")
    summary.extend(
        [
            "",
            "## Reproducibility",
            "",
            "Run from the project root with `python -m src.eda.run_eda`. The runner reads source "
            "CSVs only, keeps datasets separate, writes summary tables under `reports/eda/tables/`, "
            "and writes new visualizations under `figures/eda/`.",
            "",
        ]
    )
    return "\n".join(summary)


def run_eda(
    project_root: str | Path = PROJECT_ROOT,
    output_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run all dataset-specific profiles and analyses without changing source files."""
    root = Path(project_root).resolve()
    data_root = root / "data"
    output_root = Path(output_dir) if output_dir else root / "reports" / "eda"
    figure_root = Path(figures_dir) if figures_dir else root / "figures" / "eda"
    table_root = output_root / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    csv_paths = sorted(
        path
        for path in data_root.rglob("*.csv")
        if path.relative_to(data_root).parts[0] != "features"
    )
    if not csv_paths:
        raise FileNotFoundError(f"No CSV datasets found under {data_root}")
    data_by_name: dict[str, pd.DataFrame] = {}
    for path in csv_paths:
        relative_name = path.relative_to(root).as_posix()
        data_by_name[relative_name] = _read_csv(path)

    primary_name = "data/processed/cybercrime_cleaned.csv"
    original_name = "data/cybercrime-news-sample.csv"
    state_name = "data/official/ncrb_state_wise_2020_2024.csv"
    crime_name = "data/official/ncrb_crime_heads_2020_2024.csv"
    i4c_name = "data/official/i4c_financial_fraud_aggregates.csv"
    required = {primary_name, state_name, crime_name, i4c_name}
    missing_required = sorted(required - set(data_by_name))
    if missing_required:
        raise FileNotFoundError(
            "EDA required dataset(s) are missing: " + ", ".join(missing_required)
        )

    overviews: dict[str, dict[str, Any]] = {}
    qualities: dict[str, dict[str, Any]] = {}
    for name, frame in data_by_name.items():
        kind = DATASET_KINDS.get(Path(name).name, "supporting aggregate / research table")
        overviews[name] = build_dataset_overview(frame, name, kind)
        qualities[name] = profile_data_quality(
            frame,
            dataset_name=name,
            date_column="date" if "date" in frame.columns else None,
            month_column="month" if "month" in frame.columns else None,
            outlier_columns=(
                ["priority"]
                if name == primary_name
                else []
                if name in {state_name, crime_name, i4c_name}
                else None
            ),
        )

    profile_tables, outliers = _flatten_profiles(overviews, qualities)
    dataset_table, column_table, quality_table, missing_table, formatting_table = profile_tables
    write_table(dataset_table, table_root / "dataset_overview.csv")
    write_table(column_table, table_root / "column_profiles.csv")
    write_table(quality_table, table_root / "data_quality_summary.csv")
    write_table(missing_table, table_root / "missingness_by_column.csv")
    write_table(formatting_table, table_root / "categorical_formatting_flags.csv")
    write_table(outliers, table_root / "outlier_review_flags.csv")

    article_data = data_by_name[primary_name]
    original_data = data_by_name.get(original_name)
    column_check = validate_column_consistency(article_data)
    if column_check["missing_expected"]:
        raise ValueError(
            "Processed news sample is missing expected columns: "
            + ", ".join(column_check["missing_expected"])
        )
    article_name = "processed news sample"
    article_quality = qualities[primary_name]
    save_quality_visualizations(
        article_quality,
        article_data,
        str(figure_root),
        "processed_news",
        plot_outliers=False,
    )

    univariate = analyze_univariate(
        article_data,
        article_name,
        table_root,
        figure_root,
        numeric_columns=["priority"],
        categorical_columns=["tone", "tone_label"],
    )
    bivariate = analyze_bivariate(
        article_data,
        article_name,
        table_root,
        numeric_pair=("priority", "year") if "year" in article_data else None,
        numeric_by_category=("priority", "tone"),
        categorical_pair=("tone", "tone_label"),
    )
    article_time = analyze_article_time_series(
        article_data,
        table_root,
        figure_root,
        dataset_name="processed news sample",
    )
    text_results = analyze_text(article_data, article_name, table_root, figure_root)
    news_geography = analyze_news_geography(
        article_data, table_root, figure_root, dataset_name=article_name
    )

    state_data = data_by_name[state_name]
    crime_data = data_by_name[crime_name]
    i4c_data = data_by_name[i4c_name]
    ncrb_validation = analyze_ncrb_sources(state_data, crime_data, table_root)
    ncrb_time = analyze_ncrb_time_series(state_data, crime_data, table_root, figure_root)
    ncrb_geography = analyze_ncrb_geography(state_data, table_root, figure_root)
    state_entities = state_data.loc[
        state_data["region_type"].isin(["State", "Union Territory"])
    ]
    multivariate = analyze_multivariate(
        state_entities,
        "NCRB 2024 State-UT measures",
        [
            "cases_2024",
            "population_2024_lakhs",
            "crime_rate_2024_per_lakh",
            "chargesheeting_rate_2024",
        ],
        table_root,
        figure_root,
    )
    i4c_results = analyze_i4c_aggregates(i4c_data, table_root)

    # Supporting files receive independent descriptive statistics and, where their
    # schema includes a documented date/year column, an independent trend profile.
    supporting_summaries = []
    supporting_time_series = {}
    for name, frame in data_by_name.items():
        if name in {primary_name, original_name, state_name, crime_name, i4c_name}:
            continue
        excluded = {
            column
            for column in frame.columns
            if str(column).lower() in {"year", "month_num", "day", "period_start_year", "period_end_year"}
        }
        numeric_columns = [
            str(column)
            for column in frame.select_dtypes(include=["number"]).columns
            if column not in excluded
        ]
        if numeric_columns:
            summary = summarize_numeric(frame, numeric_columns, dataset_name=name)
            supporting_summaries.append(summary)

        categorical_columns = [
            str(column)
            for column in frame.select_dtypes(include=["object", "string", "category"]).columns
            if frame[column].nunique(dropna=True) <= 500
            and str(column).lower() not in {"source_url", "api_url"}
        ]
        for column in categorical_columns:
            frequency = category_frequency(frame, column)
            if not frequency.empty:
                write_table(
                    frequency,
                    table_root
                    / f"{safe_stem(Path(name).stem)}_{safe_stem(column)}_frequency.csv",
                )
        supporting_time_series[name] = analyze_supporting_time_series(
            frame,
            Path(name).stem,
            table_root,
            figure_root,
        )
    if supporting_summaries:
        write_table(
            pd.concat(supporting_summaries, ignore_index=True),
            table_root / "supporting_dataset_numeric_summaries.csv",
        )

    report_path = output_root / "eda_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _build_report(
            dataset_table,
            column_table,
            quality_table,
            missing_table,
            outliers,
            article_data,
            article_time,
            ncrb_time,
            i4c_data,
            text_results,
            table_root,
            figure_root,
        ),
        encoding="utf-8",
    )
    return {
        "report_path": report_path,
        "tables_dir": table_root,
        "figures_dir": figure_root,
        "dataset_count": len(data_by_name),
        "dataset_overview": dataset_table,
        "quality_profiles": quality_table,
        "article_univariate": univariate,
        "article_bivariate": bivariate,
        "article_time_series": article_time,
        "text_analysis": text_results,
        "news_geography": news_geography,
        "ncrb_time_series": ncrb_time,
        "ncrb_validation": ncrb_validation,
        "ncrb_geography": ncrb_geography,
        "ncrb_multivariate": multivariate,
        "i4c_analysis": i4c_results,
        "supporting_time_series": supporting_time_series,
        "original_news_rows": len(original_data) if original_data is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    arguments = parser.parse_args()
    result = run_eda(
        project_root=arguments.project_root,
        output_dir=arguments.output_dir,
        figures_dir=arguments.figures_dir,
    )
    print(
        f"EDA completed for {result['dataset_count']} independent CSV datasets.\n"
        f"Report: {result['report_path']}\n"
        f"Tables: {result['tables_dir']}\n"
        f"Figures: {result['figures_dir']}"
    )


if __name__ == "__main__":
    main()
