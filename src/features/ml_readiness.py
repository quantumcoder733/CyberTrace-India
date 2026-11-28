"""Evidence-based ML feasibility assessment and report generation."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.features.feature_builder import (
    DEFAULT_INPUT_PATH,
    PROJECT_ROOT,
    run_feature_pipeline,
)
from src.features.feature_validation import validate_feature_input


def _dataset_assessment(dataset: str) -> str:
    """State the specific ML boundary for every inventoried source file."""
    assessments = {
        "data/cybercrime-news-sample.csv": (
            "Raw form of the article sample; not an independent training set. "
            "No article prose or verified incident target."
        ),
        "data/processed/cybercrime_cleaned.csv": (
            "Only row-level ML candidate: conditional source-tone metadata benchmark; "
            "no text or independently verified labels."
        ),
        "data/official/ncrb_state_wise_2020_2024.csv": (
            "36 jurisdiction series over five years plus totals; descriptive only, "
            "too short for forecasting."
        ),
        "data/official/ncrb_crime_heads_2020_2024.csv": (
            "31 detail heads over five years with 20 unavailable historical cells; "
            "descriptive only."
        ),
        "data/official/i4c_financial_fraud_aggregates.csv": (
            "Six qualified statements with different measures/periods/units; "
            "no aligned ML observations."
        ),
        "data/monthly.csv": (
            "91 aggregate months; definition does not reconcile to the article sample; "
            "not a verified cybercrime series."
        ),
        "data/country_trend.csv": (
            "25 country rows with an undocumented unit/denominator; no supervised target."
        ),
        "data/tone_by_year.csv": (
            "24 aggregated year/tone rows; not article-level examples or independent labels."
        ),
        "data/top_papers.csv": (
            "25 selected research-paper records; unrelated to cybercrime outcomes and "
            "contains a duplicate."
        ),
        "data/patents_by_year.csv": (
            "19 annual patent-family observations; unrelated measurement system, not a "
            "cybercrime outcome."
        ),
        "data/patent_cpc.csv": (
            "Four patent classification aggregates; too small and unrelated to the target."
        ),
        "data/patent_offices.csv": (
            "Eleven patent-office aggregates; too small and unrelated to the target."
        ),
        "data/research_by_year.csv": (
            "26 annual research-paper aggregates; not cybercrime event observations."
        ),
    }
    if dataset in assessments:
        return assessments[dataset]
    return (
        "Small category-level summary (not article rows); no verified target or "
        "independent predictors, and not joinable to the sample."
    )


def _dataset_inventory(data_root: Path) -> list[dict[str, Any]]:
    """Read each CSV independently and return only schema-level inventory facts."""
    rows = []
    for path in sorted(data_root.rglob("*.csv")):
        if path.relative_to(data_root).parts[0] == "features":
            continue
        frame = pd.read_csv(
            path,
            dtype={"article_id": "string", "value": "string"},
            low_memory=False,
        )
        rows.append(
            {
                "dataset": path.relative_to(data_root.parent).as_posix(),
                "rows": len(frame),
                "columns": len(frame.columns),
                "schema": ", ".join(str(column) for column in frame.columns),
                "assessment": _dataset_assessment(
                    path.relative_to(data_root.parent).as_posix()
                ),
            }
        )
    return rows


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Dataset | Rows | Columns | Observed schema | ML boundary / intended use |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        schema = row["schema"].replace("|", "\\|")
        assessment = row["assessment"].replace("|", "\\|")
        lines.append(
            f"| `{row['dataset']}` | {row['rows']:,} | {row['columns']} | "
            f"{schema} | {assessment} |"
        )
    return lines


def build_readiness_report(
    processed_data: pd.DataFrame,
    feature_metadata: dict[str, Any],
    project_root: str | Path = PROJECT_ROOT,
) -> str:
    """Compose the assessment from the actual schemas and feature-build evidence."""
    validate_feature_input(processed_data)
    root = Path(project_root)
    inventory = _dataset_inventory(root / "data")
    labels = processed_data["tone"].astype("string").str.strip().str.lower()
    tone_counts = labels.value_counts().sort_index()
    tone_total = int(tone_counts.sum())
    class_rows = [
        f"| {label} | {int(count):,} | {count / tone_total * 100:.2f}% |"
        for label, count in tone_counts.items()
    ]
    matrix_rows, matrix_columns = feature_metadata["matrix_shape"]
    split_rows = []
    for split_name, values in feature_metadata["split_counts"].items():
        counts = ", ".join(
            f"{label}: {count:,}"
            for label, count in values["class_counts"].items()
        )
        split_rows.append(f"| {split_name} | {values['rows']:,} | {counts} |")

    ncrb_checks_path = root / "reports" / "eda" / "tables" / "ncrb_table_reconciliation.csv"
    if ncrb_checks_path.exists():
        ncrb_checks = pd.read_csv(ncrb_checks_path)
        ncrb_match_count = int(ncrb_checks["matches"].fillna(False).astype(bool).sum())
        ncrb_check_count = len(ncrb_checks)
        ncrb_validation = (
            f"{ncrb_match_count}/{ncrb_check_count} passing arithmetic checks"
        )
    else:
        ncrb_validation = "not available in the existing EDA outputs"

    report = [
        "# CYBERTRACE INDIA — Machine Learning Readiness Assessment",
        "",
        "## Executive decision",
        "",
        "**No dataset supports a validated cybercrime-incidence, fraud-risk, or transaction-level "
        "supervised model.** The one bounded, conditional ML exercise prepared here is a "
        "**metadata-only prediction of the news source's coarse tone label**. It is a weak-label "
        "methodology exercise, not sentiment analysis, article classification, or prediction of "
        "real-world cybercrime.",
        "",
        "The generated feature matrix is for review and later model evaluation only. No estimator "
        "was fitted, no score is claimed, and no dashboard was built.",
        "",
        "## Scope and evidence reviewed",
        "",
        "The assessment reviewed the EDA report and its dataset/column profiles, missingness and "
        "quality summaries, tone frequency/crosstab, article time-series and tag-frequency tables, "
        "NCRB reconciliation and numeric summaries, the primary cleaning/validation code, the "
        "dataset audit, project source-use policy, and official NCRB/I4C provenance metadata.",
        "",
        f"The project contains **{len(inventory)} CSV files**. The original and processed news "
        "tables are two representations of the same 24,600 article IDs, not independent samples. "
        "The inventory below describes every file independently; it does not imply that rows can "
        "be joined or compared.",
        "",
        *_markdown_table(inventory),
        "",
        "### Key dataset facts",
        "",
        "- Processed news sample: 24,600 rows × 24 columns, with one unique article ID per row; "
        "24,534 rows have a non-missing source `tone` label.",
        "- There is no article title or body/text field. Supplied `themes`, `keywords`, and "
        "`matched_terms` are metadata, not article prose.",
        "- In the processed table, `themes` is missing for 10,397 rows (42.26%), `keywords` for "
        "13,778 (56.01%), and `matched_terms` for 0. `country`, `state`, `city`, and `continent` "
        "are missing for 57.33%, 67.63%, 72.39%, and 57.04%, respectively.",
        "- The source cleaning pipeline retains every row, normalizes tags and categories, and "
        "derives date components. It does not establish label provenance or priority-score meaning.",
        "- The audit says support tables do not reconcile to the article sample: `monthly.csv` "
        "has 97,895 counts versus 24,600 sample records, with no exact monthly matches in 91 "
        "shared months; aggregate definitions remain uncertain.",
        "- Official NCRB figures are registered cases for 2020–2024, not complaint or transaction "
        "records. The EDA reconciliation table contains "
        f"{ncrb_validation}; this validates "
        "transcription/reconciliation, not the administrative collection process.",
        "- I4C contains six qualified aggregate statements with mixed periods, units, and measures; "
        "it is not a yearly row-level training set.",
        "",
        "Relevant evidence: [EDA report](eda/eda_report.md), [dataset inventory](eda/tables/dataset_overview.csv), "
        "[column profiles](eda/tables/column_profiles.csv), [missingness](eda/tables/missingness_by_column.csv), "
        "[quality summary](eda/tables/data_quality_summary.csv), [tone frequencies](eda/tables/processed_news_sample_tone_frequency.csv), "
        "[tone-label frequencies](eda/tables/processed_news_sample_tone_label_frequency.csv), "
        "[tone cross-tab](eda/tables/processed_news_sample_tone_by_tone_label_crosstab.csv), "
        "[official source metadata](../data/official/SOURCE_METADATA.md), "
        "[data-source policy](../DATA_SOURCES.md).",
        "",
        "## Feasibility by candidate task",
        "",
        "### A. News article classification (cybercrime vs. non-cybercrime)",
        "",
        "- **Target and labels:** no verified binary incident/class label exists. The sample was "
        "already collected as cybercrime-related news, so it has no documented negative class.",
        "- **Inputs / observations:** article metadata and tags exist for 24,600 articles, but "
        "titles and bodies do not. The 24,600 records are not a labeled cybercrime/non-cybercrime "
        "benchmark.",
        "- **Missingness / class balance:** geographic and tag fields are substantially missing; "
        "class balance cannot be calculated because no two-class labels exist.",
        "- **Leakage / evaluation:** `matched_terms` appears tied to collection selection; using it "
        "to distinguish the selected articles would be circular. There is no held-out negative "
        "set or independent ground truth.",
        "- **Strategy / academic decision:** no valid train/test evaluation is possible. Not "
        "defensible without a broader article corpus and independently adjudicated labels.",
        "",
        "### B. Cybercrime theme classification",
        "",
        "- **Target:** `themes` is a missing, semicolon-separated set of source metadata tags, not "
        "a curated single label. It has 2,769 distinct full-cell strings; 10,397 records have no "
        "theme value. This count is not the number of unique atomic theme labels.",
        "- **Inputs / usable observations:** candidate metadata includes `keywords` (56.01% "
        "missing), `matched_terms` (complete), dates, and other tags. Only 14,203 rows have a "
        "non-missing `themes` cell, and raw article text is absent.",
        "- **Label reliability / balance:** no annotation guide, human validation, or atomic "
        "multi-label target list is supplied; per-class balance for a defensible target is "
        "therefore unknown.",
        "- **Leakage / evaluation:** theme, keyword, and matched-term fields may be generated from "
        "the same upstream article metadata. Predicting a field from related extracted fields "
        "would measure source-tag agreement, not independently verified theme classification.",
        "- **Strategy / academic decision:** multi-label split-by-time evaluation would be required "
        "after obtaining source definitions and validated labels. Not currently defensible as a "
        "substantive cybercrime classifier.",
        "",
        "### C. Source-tone metadata classification (conditional primary task)",
        "",
        "- **Target:** predict the source-provided three-level `tone` value (`negative`, `neutral`, "
        "`positive`) only. Do not call this human sentiment or cybercrime severity.",
        "- **Inputs:** phrase-level TF-IDF features from `themes`, `keywords`, and `matched_terms`, "
        "plus publication year and cyclical month/weekday features. No title/body text is available.",
        f"- **Usable observations:** {tone_total:,} labeled rows; "
        f"{len(processed_data) - tone_total:,} rows have a missing target and are excluded from "
        "the derived feature matrix with the count recorded.",
        "- **Class balance:**",
        "| Source tone | Labeled articles | Share |",
        "| --- | ---: | ---: |",
        *class_rows,
        "- **Missingness:** the model-ready feature builder treats missing tag cells as empty "
        "tag sets and adds a field-specific missingness indicator. The source label is never "
        "imputed. `matched_terms` is complete in this sample.",
        "- **Label reliability:** values are source-provided but their generating method and "
        "human validation are undocumented. `tone_label` is an exact finer-grained proxy of "
        "`tone` (all negative sublabels map to negative, `none` maps to neutral, and positive "
        "sublabels map to positive); it is excluded to prevent target leakage.",
        "- **Other leakage controls:** `priority` is excluded because its scale/meaning is "
        "undocumented and may be a same-source proxy. Article IDs, URLs, geography, organization "
        "and place entities are also excluded as identifiers, high-cardinality, or sparse metadata.",
        "- **Evaluation:** fixed chronological partitions: training through 2023, validation "
        "during 2024, and final holdout from 2025 through the available partial 2026 period. "
        "Fit tag vocabularies and year scaling on training rows only. Compare against a majority "
        "baseline; report macro-F1, balanced accuracy, per-class precision/recall, and a confusion "
        "matrix. Accuracy alone is misleading given the rare neutral class.",
        "- **Academic decision:** conditionally defensible as a weak-label, metadata-to-source-label "
        "benchmark if described exactly that way and evaluated chronologically. It is not "
        "defensible as sentiment analysis or as a claim about article meaning until the label "
        "definition is documented and independently reviewed.",
        "",
        "| Split | Labeled rows | Class counts |",
        "| --- | ---: | --- |",
        *split_rows,
        "",
        "### D. Article sentiment from article text",
        "",
        "- **Target / inputs / labels:** tone labels exist, but no title/body text exists. Therefore "
        "there are no text inputs with which to train or validate article sentiment analysis.",
        "- **Usable observations / class balance:** the source label counts above do not solve the "
        "missing-text problem; no text-labeled rows are available.",
        "- **Leakage / evaluation / decision:** substituting extracted tags or `tone_label` for "
        "prose would change the task and risk circularity. Not currently supported. Obtain article "
        "text under a documented license and human-annotated sentiment labels.",
        "",
        "### E. NCRB state-level trend analysis and forecasting",
        "",
        "- **Target / inputs:** potential target is next-year State/UT registered-case count; "
        "available predictors are the prior annual counts and jurisdiction. Population and rates "
        "are reported only for 2024.",
        "- **Usable observations:** 36 jurisdiction rows × 5 annual values (180 jurisdiction-year "
        "cells), plus official subtotal rows that must not be treated as observations. There are "
        "only four year-to-year transitions per jurisdiction.",
        "- **Labels / missingness / balance:** case counts are administrative observations, not "
        "verified incident labels. State table counts are complete, but rates/population are "
        "single-year fields. Regression class balance is not applicable.",
        "- **Leakage / evaluation:** 2024 population/rate fields are derived from or contemporaneous "
        "with the 2024 outcome and must not predict that same outcome. A valid rolling-origin "
        "evaluation has too few time points and no post-2024 outcome in these files.",
        "- **Academic decision:** defensible for descriptive comparisons only, not for claiming "
        "forecasting performance. More historical and future annual observations, consistent "
        "definitions, and jurisdiction-level covariates are required.",
        "",
        "### F. NCRB crime-head prediction / forecasting",
        "",
        "- **Target / inputs:** annual registered cases by crime head; only five years are present.",
        "- **Usable observations:** 31 detail categories across five columns (155 possible "
        "category-year cells); 20 early-year cells are unavailable, and official subtotals/totals "
        "are not additional categories.",
        "- **Labels / missingness / balance:** source counts are administrative outcomes; dash "
        "cells remain unavailable rather than zero. No class balance applies to regression.",
        "- **Leakage / evaluation / academic decision:** there is no independent predictor set, "
        "only four possible temporal transitions, and categories/definitions change. No credible "
        "forecast evaluation can be established from five years; keep this descriptive.",
        "",
        "### G. I4C complaint / financial amount prediction",
        "",
        "- **Target / inputs / observations:** six aggregate statements cover different measures, "
        "periods/as-of dates, units, and qualifiers; there is no annual aligned feature-target set.",
        "- **Labels / missingness / balance:** no per-complaint or per-year labels; temporal fields "
        "are intentionally missing when not reported. Classification balance is not applicable.",
        "- **Leakage / evaluation / academic decision:** converting cumulative qualified amounts "
        "into yearly points would fabricate observations. Not suitable for supervised ML or "
        "transaction-level fraud detection.",
        "",
        "### H. Other supporting CSVs",
        "",
        "The remaining country/state/city/theme/organisation summaries, `monthly.csv`, "
        "`tone_by_year.csv`, patent summaries, research summaries, and `top_papers.csv` are "
        "independent aggregates or records from different measurement systems. They have no "
        "verified row-level cybercrime target and cannot be joined to the article sample. Small "
        "category tables (roughly 4–182 rows), unclear denominators, and duplicated/selected "
        "aggregates make them unsuitable as supervised training sets. `top_papers.csv` has 25 "
        "selected records, two missing DOI values, and one duplicated row beyond the first.",
        "",
        "## Recommendation",
        "",
        "### Primary ML task (conditional)",
        "",
        "**Weak-label source-tone metadata classification** is the only task prepared for a later "
        "baseline model. The project already contains 24,534 source labels and independent "
        "metadata features, allowing students to practice leakage control, sparse text/tag "
        "vectorization, chronological validation, and imbalanced-class metrics. Its claim must "
        "remain limited to reproducing the source's coarse label, not understanding article "
        "sentiment or predicting cybercrime.",
        "",
        "Recommended later baselines: majority-class dummy classifier, class-weighted multinomial "
        "logistic regression, and linear SVM. Compare all with the same fixed time split. Use "
        "macro-F1 and balanced accuracy as primary metrics, with per-class recall/precision and "
        "a confusion matrix; report accuracy only alongside them. No model was trained in this phase.",
        "",
        "### Optional secondary analysis (not an ML forecast)",
        "",
        "**Descriptive NCRB state/UT registered-case trend comparison for 2020–2024**, using "
        "official case counts and rates exactly as sourced. Show absolute counts and, for 2024 "
        "only, the source's per-lakh rates; avoid risk rankings and do not infer missing "
        "population-rate years. The five-year window is insufficient for a defensible forecast.",
        "",
        "## Feature engineering implemented",
        "",
        f"- **Phrase-level TF-IDF:** separate vectorizers preserve `themes`, `keywords`, and "
        "`matched_terms` as distinct semicolon-delimited tag sources; rare tags are filtered. "
        "Vocabularies and inverse-document frequencies are fitted on training rows only.",
        "- **Missingness indicators:** tag fields use an empty tag set for vectorization while "
        "separate flags preserve whether a field was missing. Missing target labels are not imputed.",
        "- **Calendar encodings:** publication year is standardized from the training period only; "
        "month and weekday are represented cyclically with sine/cosine values.",
        "- **Categorical target:** `tone` remains the target string in the manifest, not an input "
        "feature. `tone_label` is excluded because it deterministically proxies the target.",
        "- **Temporal splits:** train through 2023, validation 2024, test 2025 onward. These are "
        "fixed time splits, not random splits; new vocabulary is never learned from held-out years.",
        "- **Sparse output:** the feature matrix is CSR-compressed to avoid storing mostly-zero "
        "tag indicators as a large dense file.",
        f"- **Generated dimensions:** {matrix_rows:,} labeled articles × {matrix_columns:,} "
        "features: "
        f"{feature_metadata['tag_vocabulary_sizes']['themes']:,} theme-tag features, "
        f"{feature_metadata['tag_vocabulary_sizes']['keywords']:,} keyword features, "
        f"{feature_metadata['tag_vocabulary_sizes']['matched_terms']:,} matched-term features, "
        "five calendar features, and three tag-missingness indicators.",
        "",
        "## Generated artifacts",
        "",
        "- `data/features/news_tone_features.npz` — sparse feature matrix; row order matches manifest.",
        "- `data/features/news_tone_manifest.csv` — article ID, publication date, source-tone target, "
        "and temporal split; article IDs are metadata only and are not predictors.",
        "- `data/features/news_tone_feature_metadata.json` — feature names, vectorizer settings, "
        "class/split counts, exclusions, and train-only scaling metadata.",
        "- `reports/ml_readiness_report.md` — this assessment and implementation rationale.",
        "",
        "Original data files are read-only inputs. The 66 unlabeled-tone rows are excluded from the "
        "derived supervised feature matrix and their count is reported; all original records remain "
        "unchanged.",
        "",
        "## Limitations and additional data required",
        "",
        "- Obtain source/API documentation for tone, tone_label, priority, themes, keywords, and "
        "matched_terms, including extraction versions and any label-generation rules.",
        "- Obtain licensed article titles/bodies and independently reviewed labels before claiming "
        "sentiment analysis, topic classification, or cybercrime/non-cybercrime classification.",
        "- For theme classification, create a documented atomic multi-label taxonomy and human-"
        "annotated examples with inter-annotator agreement.",
        "- For NCRB forecasting, collect a substantially longer consistent annual series and "
        "predefine a rolling-origin validation protocol; never treat registered cases as complaints "
        "or individual incidents.",
        "- For financial fraud detection, obtain de-identified transaction- or complaint-level "
        "data with confirmed outcomes, event timestamps, sampling/label definitions, privacy "
        "authorization, and a time-based holdout. Aggregated I4C/NCRB tables cannot substitute.",
        "- Selection bias, missing tags, upstream extraction changes, and geographic metadata "
        "ambiguity remain. Chronological evaluation reduces random-split leakage but cannot resolve "
        "unknown source methodology.",
        "",
        "## Reproducibility",
        "",
        "From the project root, run `python -m src.features.ml_readiness` to regenerate the feature "
        "artifacts and this report. This command prepares data only; it does not fit an ML estimator.",
        "",
    ]
    return "\n".join(report)


def run_ml_readiness(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the conditional feature set and write its evidence-based report."""
    root = Path(PROJECT_ROOT)
    features_dir = Path(output_dir) if output_dir else root / "data" / "features"
    report_file = (
        Path(report_path)
        if report_path
        else root / "reports" / "ml_readiness_report.md"
    )
    dataset, paths = run_feature_pipeline(input_path, features_dir)
    processed_data = pd.read_csv(
        input_path,
        dtype={"article_id": "string"},
        low_memory=False,
    )
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        build_readiness_report(processed_data, dataset.metadata, root),
        encoding="utf-8",
    )
    return {
        "dataset": dataset,
        "feature_paths": paths,
        "report_path": report_file,
    }


if __name__ == "__main__":
    result = run_ml_readiness()
    print("ML readiness report:", result["report_path"])
    print("Feature artifacts:")
    for path in result["feature_paths"].values():
        print(path)
