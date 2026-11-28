# CYBERTRACE INDIA — Exploratory Data Analysis

## Scope and interpretation

This report profiles each CSV as an independent source. It does not join source populations, create record-level matches, or treat counts with different units as interchangeable.

- **News sample:** one row is an article metadata record. Article volume measures media coverage, not cybercrime incidence, complaints, victims, or transactions.
- **NCRB:** counts are registered cases under the official scope, not individual complaints or transactions. Jurisdiction rankings are descriptive, not risk rankings.
- **I4C/NCRP/CFCFRMS:** each value retains its reported qualifier, unit, source system, and period/as-of date; multi-year values are not annualized.
- Existing figures in `figures/` were not overwritten. New figures are written to `figures/eda/`.

## Dataset inventory

| dataset | rows | columns | memory_usage_bytes | observation_unit |
| --- | --- | --- | --- | --- |
| data/cities.csv | 58 | 4 | 4785 | as documented by this source's rows and columns |
| data/continents.csv | 6 | 4 | 619 | as documented by this source's rows and columns |
| data/countries.csv | 31 | 4 | 2654 | as documented by this source's rows and columns |
| data/country_tone.csv | 17 | 4 | 1524 | as documented by this source's rows and columns |
| data/country_trend.csv | 25 | 9 | 3173 | as documented by this source's rows and columns |
| data/cybercrime-news-sample.csv | 24600 | 16 | 21129510 | article metadata record; not a verified incident |
| data/monthly.csv | 91 | 4 | 7412 | as documented by this source's rows and columns |
| data/official/i4c_financial_fraud_aggregates.csv | 6 | 11 | 4138 | qualified aggregate statement |
| data/official/ncrb_crime_heads_2020_2024.csv | 35 | 7 | 6391 | crime-head-year registered-case count or official subtotal |
| data/official/ncrb_state_wise_2020_2024.csv | 39 | 10 | 7183 | State/UT-year registered-case count or official subtotal |
| data/organisations.csv | 60 | 2 | 4103 | as documented by this source's rows and columns |
| data/patent_cpc.csv | 4 | 2 | 376 | as documented by this source's rows and columns |
| data/patent_offices.csv | 11 | 2 | 781 | as documented by this source's rows and columns |
| data/patents_by_year.csv | 19 | 3 | 588 | as documented by this source's rows and columns |
| data/processed/cybercrime_cleaned.csv | 24600 | 24 | 24628179 | article metadata record; not a verified incident |
| data/research_by_year.csv | 26 | 4 | 964 | as documented by this source's rows and columns |
| data/states_india.csv | 35 | 4 | 3034 | as documented by this source's rows and columns |
| data/states_us.csv | 49 | 4 | 4126 | as documented by this source's rows and columns |
| data/themes.csv | 182 | 4 | 20195 | as documented by this source's rows and columns |
| data/tone_by_year.csv | 24 | 3 | 1876 | as documented by this source's rows and columns |
| data/top_papers.csv | 25 | 7 | 9498 | as documented by this source's rows and columns |

Full dataset and column profiles: [`dataset_overview.csv`](tables/dataset_overview.csv) and [`column_profiles.csv`](tables/column_profiles.csv).
These tables include observed dtypes, measurement-scale labels where defensible, unique values, missingness, and high-cardinality flags. The flag is a heuristic for categorical/identifier fields (at least 500 distinct values, or at least 50 values covering half the rows); it is not applied to numeric measurements.

## Primary news sample

- Processed table dimensions: **24,600 rows × 24 columns**.
- Valid article dates span **2019-01-01 to 2026-07-23**.
- Unique article IDs: **24,600**.
- Exact duplicate rows: **0**; duplicate article-ID rows: **0**.
- Invalid non-empty dates: **0**; date/month mismatches: **0**.
- Cell completeness: **80.99%**.
- Aggregation note: Counts are unique article records in this sample. The 12-month rolling mean and seasonal summary describe media-sample coverage, not cybercrime incidence.
- `priority` IQR review: **404** values fall outside [5.5, 9.5]. This is a review flag, not a deletion rule.

### Missingness (highest among processed-news columns)

| column | missing_count | missing_pct |
| --- | --- | --- |
| city | 17809 | 72.394 |
| state | 16638 | 67.634 |
| country | 14103 | 57.329 |
| continent | 14033 | 57.045 |
| keywords | 13778 | 56.008 |
| organisations | 12891 | 52.402 |
| places | 12030 | 48.902 |
| themes | 10397 | 42.264 |
| priority | 432 | 1.756 |
| tone_label | 66 | 0.268 |

Missing values are reported, not filled. Geographic and theme fields are sparse; an absent value is not interpreted as zero or as evidence that an event did not occur.

### Univariate, bivariate, and multivariate analysis

Numeric distributions are reported for the source `priority` score; its scale meaning is undocumented, so its values are not interpreted as crime severity. Tone and tone-label frequencies, unique-article tag counts, and descriptive priority-by-tone summaries are saved as separate tables.

Histograms and box plots are used for the discrete `priority` score. KDE smoothing is intentionally omitted because no continuous article-level measure is documented.

Spearman association between the ordinal priority score and calendar year is descriptive only. Tone and tone_label are related labels, so their crosstab is not an independent-outcome test. No causal interpretation is made. The article table has only one source numeric score, so a larger generic correlation matrix would be misleading.
Numeric summaries include mean, median, mode, standard deviation, variance, minimum, quartiles, maximum, IQR, skewness, and kurtosis where defined. See [article priority summary](tables/processed_news_sample_numeric_summary.csv), [NCRB State/UT summaries](tables/ncrb_state_jurisdiction_numeric_summary.csv), [NCRB crime-head summaries](tables/ncrb_crime_head_numeric_summary.csv), and [independent supporting-table summaries](tables/supporting_dataset_numeric_summaries.csv).
Tone × tone-label counts and row shares are saved in `tables/processed_news_sample_tone_by_tone_label_crosstab.csv` and `tables/processed_news_sample_tone_by_tone_label_row_share.csv`.

### Time series and seasonality

| year | unique_articles | months_observed | complete_calendar_year | year_over_year_change_pct |
| --- | --- | --- | --- | --- |
| 2019 | 1199 | 12 | True | — |
| 2020 | 1690 | 12 | True | 40.951 |
| 2021 | 2189 | 12 | True | 29.527 |
| 2022 | 2706 | 12 | True | 23.618 |
| 2023 | 3411 | 12 | True | 26.053 |
| 2024 | 4655 | 12 | True | 36.47 |
| 2025 | 5808 | 12 | True | 24.769 |
| 2026 | 2942 | 7 | False | — |

Monthly counts use unique article IDs in the sample. The 12-month rolling mean and the calendar-month summaries describe the available media sample only. Partial years are marked in the output table; seasonal summaries include only complete calendar years represented in the sample.

### Text and tone

No article title or body/text column exists in the inspected primary schema. Word frequencies therefore describe supplied theme/keyword/matched-term tags, not article prose.
Theme/keyword/organisation/place/matched-term fields are semicolon-separated metadata. Frequencies count each tag once per unique article. Word counts are derived from supplied theme/keyword/matched-term tags, not article prose.

### News geography

The `country`, `continent`, `state`, and `city` fields are treated as article metadata labels. They are not assumed to be victim, offender, incident, or police-jurisdiction locations. No map is generated from these fields.

## NCRB registered-case analysis

- Jurisdictions represented: **36** State/UT rows.
- Observation window: **2020–2024** (5 annual observations); this is a short descriptive series, not a basis for long-horizon forecasting.

### All India totals as published

| year | registered_cases | year_over_year_change_pct |
| --- | --- | --- |
| 2020 | 50035 | — |
| 2021 | 52974 | 5.874 |
| 2022 | 65893 | 24.387 |
| 2023 | 86420 | 31.152 |
| 2024 | 101928 | 17.945 |

### Highest State/UT registered-case counts in 2024

| state_ut | region_type | registered_cases | rank_within_year |
| --- | --- | --- | --- |
| Telangana | State | 27230 | 1 |
| Karnataka | State | 21993 | 2 |
| Uttar Pradesh | State | 11073 | 3 |
| Maharashtra | State | 9922 | 4 |
| Bihar | State | 6380 | 5 |

These are raw registered-case counts; population size and the source's comparison caveat must be considered. Do not describe the ranking as a ranking of cybercrime risk.

### Crime-head composition (2024 only)

| crime_head | registered_cases | share_of_2024_all_india_pct |
| --- | --- | --- |
| Computer Related Offences | 36,920 | 36.222 |
| Fraud | 29,758 | 29.195 |
| Cheating | 19,296 | 18.931 |
| Publication/transmission of obscene / sexually explicit act in electronic form | 6,990 | 6.858 |
| Other Offences | 4,109 | 4.031 |

The long-format crime-head table preserves missing source cells (20 missing crime-head/year values). Composition is calculated only for 2024 when detailed rows reconcile to the published All India total; earlier years with source dashes are not treated as complete totals.

## I4C financial-fraud aggregate analysis

| period_start_year | period_end_year | as_of_date | measure | value | value_unit | qualifier |
| --- | --- | --- | --- | --- | --- | --- |
| 2021 | 2025 | — | financial_fraud_complaints | 6589201 | complaints | more than |
| 2021 | 2025 | — | reported_financial_amount | 55050 | crore | more than |
| 2021 | 2025 | — | amount_marked_as_lien | 8189 | crore | more than |
| 2021 | 2025 | — | fir_registered | 195760 | FIRs | more than |
| — | — | 2026-06-30 | complaints_covered_by_amount_saved_statement | 32.80 | lakh complaints | more than |
| — | — | 2026-06-30 | financial_amount_saved | 11158 | crore | more than |

These are separate qualified aggregate statements. No annual observations, ratios, verified-loss values, or combined financial totals are inferred. Different units and periods are not placed on a common chart scale.

## Data quality, outliers, and limitations

- Full per-column missingness, duplicate, date, and IQR review flags are in `tables/data_quality_summary.csv`, `tables/missingness_by_column.csv`, and `tables/outlier_review_flags.csv`.
- Categorical whitespace and case-variant checks are in `tables/categorical_formatting_flags.csv`; they flag potential inconsistencies but do not normalize or overwrite labels.
- IQR flags identify values for review only. They are not invalidity decisions, and no observation was removed or capped.
- Keep unavailable geography and metadata missing; do not convert it to zero. Review date/month mismatches and invalid dates against the source rather than inferring a correction.
- Review IQR-flagged values in context. Do not delete valid large jurisdiction counts or priority scores solely because they lie beyond a statistical fence.
- Canonicalize inconsistent labels only with a documented mapping and retain the original label. Do not infer incident/victim locations from article mentions.
- IDs, URLs, and other high-cardinality fields are retained for auditability but excluded from predictor-like analyses; see the high-cardinality profile.
- Supporting aggregate files are profiled and summarized independently. Their counts are not reconciled or compared to the article sample by this EDA runner.
- Legacy aggregate figures and datasets may have separate, incompletely documented denominators; use their own labels and provenance before interpreting them.

### High-cardinality columns (first 25)

| dataset | column | unique_non_missing | missing_pct |
| --- | --- | --- | --- |
| data/cities.csv | city | 58 | 0 |
| data/cybercrime-news-sample.csv | article_id | 24600 | 0 |
| data/cybercrime-news-sample.csv | state | 500 | 67.634 |
| data/cybercrime-news-sample.csv | city | 1174 | 72.394 |
| data/cybercrime-news-sample.csv | themes | 2769 | 42.264 |
| data/cybercrime-news-sample.csv | keywords | 4104 | 56.008 |
| data/cybercrime-news-sample.csv | organisations | 8211 | 52.402 |
| data/cybercrime-news-sample.csv | places | 8248 | 48.902 |
| data/cybercrime-news-sample.csv | api_url | 24600 | 0 |
| data/organisations.csv | organisation | 60 | 0 |
| data/processed/cybercrime_cleaned.csv | article_id | 24600 | 0 |
| data/processed/cybercrime_cleaned.csv | state | 500 | 67.634 |
| data/processed/cybercrime_cleaned.csv | city | 1174 | 72.394 |
| data/processed/cybercrime_cleaned.csv | themes | 2769 | 42.264 |
| data/processed/cybercrime_cleaned.csv | keywords | 4104 | 56.008 |
| data/processed/cybercrime_cleaned.csv | organisations | 8211 | 52.402 |
| data/processed/cybercrime_cleaned.csv | places | 8248 | 48.902 |
| data/processed/cybercrime_cleaned.csv | api_url | 24600 | 0 |
| data/themes.csv | theme | 182 | 0 |

## Generated figures

- [`country_trend_top_entity_trends.png`](../../figures/eda/country_trend_top_entity_trends.png)
- [`monthly_all_news_articles_monthly.png`](../../figures/eda/monthly_all_news_articles_monthly.png)
- [`monthly_articles_monthly.png`](../../figures/eda/monthly_articles_monthly.png)
- [`monthly_per_10k_news_monthly.png`](../../figures/eda/monthly_per_10k_news_monthly.png)
- [`ncrb_2024_state-ut_measures_cases_2024_vs_crime_rate_2024_per_lakh.png`](../../figures/eda/ncrb_2024_state-ut_measures_cases_2024_vs_crime_rate_2024_per_lakh.png)
- [`ncrb_2024_state-ut_measures_cases_2024_vs_population_2024_lakhs.png`](../../figures/eda/ncrb_2024_state-ut_measures_cases_2024_vs_population_2024_lakhs.png)
- [`ncrb_2024_state-ut_measures_spearman_heatmap.png`](../../figures/eda/ncrb_2024_state-ut_measures_spearman_heatmap.png)
- [`ncrb_all_india_registered_cases.png`](../../figures/eda/ncrb_all_india_registered_cases.png)
- [`ncrb_jurisdiction_comparison_latest_year.png`](../../figures/eda/ncrb_jurisdiction_comparison_latest_year.png)
- [`ncrb_top_crime_heads_2024.png`](../../figures/eda/ncrb_top_crime_heads_2024.png)
- [`ncrb_top_jurisdictions_trend.png`](../../figures/eda/ncrb_top_jurisdictions_trend.png)
- [`patents_by_year_all_patent_families_yearly.png`](../../figures/eda/patents_by_year_all_patent_families_yearly.png)
- [`patents_by_year_patent_families_yearly.png`](../../figures/eda/patents_by_year_patent_families_yearly.png)
- [`processed_news_missingness.png`](../../figures/eda/processed_news_missingness.png)
- [`processed_news_sample_country_labels_top.png`](../../figures/eda/processed_news_sample_country_labels_top.png)
- [`processed_news_sample_keywords_top.png`](../../figures/eda/processed_news_sample_keywords_top.png)
- [`processed_news_sample_matched_terms_top.png`](../../figures/eda/processed_news_sample_matched_terms_top.png)
- [`processed_news_sample_monthly_unique_articles.png`](../../figures/eda/processed_news_sample_monthly_unique_articles.png)
- [`processed_news_sample_organisations_top.png`](../../figures/eda/processed_news_sample_organisations_top.png)
- [`processed_news_sample_places_top.png`](../../figures/eda/processed_news_sample_places_top.png)
- [`processed_news_sample_priority_boxplot.png`](../../figures/eda/processed_news_sample_priority_boxplot.png)
- [`processed_news_sample_priority_histogram.png`](../../figures/eda/processed_news_sample_priority_histogram.png)
- [`processed_news_sample_seasonality_complete_years.png`](../../figures/eda/processed_news_sample_seasonality_complete_years.png)
- [`processed_news_sample_state_labels_top.png`](../../figures/eda/processed_news_sample_state_labels_top.png)
- [`processed_news_sample_tag_word_top.png`](../../figures/eda/processed_news_sample_tag_word_top.png)
- [`processed_news_sample_themes_top.png`](../../figures/eda/processed_news_sample_themes_top.png)
- [`processed_news_sample_tone_frequency.png`](../../figures/eda/processed_news_sample_tone_frequency.png)
- [`processed_news_sample_tone_label_frequency.png`](../../figures/eda/processed_news_sample_tone_label_frequency.png)
- [`processed_news_sample_yearly_unique_articles.png`](../../figures/eda/processed_news_sample_yearly_unique_articles.png)
- [`research_by_year_all_papers_yearly.png`](../../figures/eda/research_by_year_all_papers_yearly.png)
- [`research_by_year_papers_yearly.png`](../../figures/eda/research_by_year_papers_yearly.png)
- [`research_by_year_per_10k_papers_yearly.png`](../../figures/eda/research_by_year_per_10k_papers_yearly.png)
- [`tone_by_year_tone_by_year.png`](../../figures/eda/tone_by_year_tone_by_year.png)
- [`top_papers_citations_yearly.png`](../../figures/eda/top_papers_citations_yearly.png)
- [`top_papers_n_authors_yearly.png`](../../figures/eda/top_papers_n_authors_yearly.png)

## Reproducibility

Run from the project root with `python -m src.eda.run_eda`. The runner reads source CSVs only, keeps datasets separate, writes summary tables under `reports/eda/tables/`, and writes new visualizations under `figures/eda/`.
