# CYBERTRACE INDIA — Dataset Audit

**Audit scope:** Read-only inspection of the project directory and CSV files in `data/`.  
**Profiling method:** Pandas 3.0.5 `read_csv` with default CSV parsing; no files were changed.  
**Important scope note:** The project contains one article-level sample and 16 additional CSV tables. Findings below distinguish the article sample from the separate aggregate/research tables.

## Executive summary

The main file, `data/cybercrime-news-sample.csv`, contains **24,600 rows and 16 columns** (6,446,931 bytes, about 6.15 MiB). It appears to be a structured collection of cybercrime-related news-article metadata spanning **2019-01-01 to 2026-07-23**. It is not a record of police complaints, verified cybercrime incidents, victims, financial losses, or case outcomes. No article title or article body is included.

The main file has no exact duplicate rows and no duplicate `article_id` values. It has substantial missingness in location and extracted metadata. The date and month strings agree in every row, but they should be parsed to date/period types before time-series work. There are location-label inconsistencies and multiple aggregate files whose totals do not reconcile with the article sample; their definitions and source populations need to be established before combining them.

**Best-supported analyses:** article-mention trends, descriptive comparisons of the supplied metadata, and exploratory analysis of tone/theme/tag patterns—with explicit caveats that news coverage and metadata are not incident prevalence. **Not supported by the available columns:** predicting victim loss, incident severity, victim identity, or a verified fraud/cybercrime outcome.

## 1. Project inventory

The project root contains three folders and 28 files:

| Path | Format | Size | Notes |
|---|---:|---:|---|
| `.vscode/settings.json` | JSON | 68 bytes | VS Code Python environment setting |
| `cybercrime-research-paper.pdf` | PDF | 740,556 bytes | Research-paper file; no project data dictionary was available in the inspected files |
| `data/` | Folder | — | 17 CSV files listed below |
| `figures/` | Folder | — | 9 PNG figures listed below |

No application source code, notebook, README, test suite, or project-level data dictionary was present in the inspected directory.

### Data files

All 17 files in `data/` are comma-separated CSV text files and were readable with Pandas. The `shape` is rows × columns.

| File | Bytes | Shape | Columns |
|---|---:|---:|---|
| `cities.csv` | 1,371 | 58 × 4 | `city`, `articles_2023_2026`, `share_pct`, `lift_vs_all_news` |
| `continents.csv` | 207 | 6 × 4 | `continent`, `articles_2023_2026`, `share_pct`, `lift_vs_all_news` |
| `countries.csv` | 810 | 31 × 4 | `country`, `articles_2023_2026`, `share_pct`, `lift_vs_all_news` |
| `country_tone.csv` | 495 | 17 × 4 | `country`, `labelled_articles`, `negative_pct_topic`, `negative_pct_all_news` |
| `country_trend.csv` | 1,386 | 25 × 9 | `country`, `2019`, `2020`, `2021`, `2022`, `2023`, `2024`, `2025`, `2026_jan_jul` |
| `cybercrime-news-sample.csv` | 6,446,931 | 24,600 × 16 | Article-level table; detailed below |
| `monthly.csv` | 2,441 | 91 × 4 | `month`, `articles`, `all_news_articles`, `per_10k_news` |
| `organisations.csv` | 949 | 60 × 2 | `organisation`, `articles_2023_2026` |
| `patent_cpc.csv` | 63 | 4 × 2 | `cpc_class`, `families_2015_2024` |
| `patent_offices.csv` | 94 | 11 × 2 | `office`, `families_2015_2024` |
| `patents_by_year.csv` | 346 | 19 × 3 | `year`, `patent_families`, `all_patent_families` |
| `research_by_year.csv` | 626 | 26 × 4 | `year`, `papers`, `all_papers`, `per_10k_papers` |
| `states_india.csv` | 942 | 35 × 4 | `state`, `articles_2023_2026`, `share_pct`, `lift_vs_country_news` |
| `states_us.csv` | 1,197 | 49 × 4 | `state`, `articles_2023_2026`, `share_pct`, `lift_vs_country_news` |
| `themes.csv` | 9,818 | 182 × 4 | `theme`, `articles_2023_2026`, `share_pct`, `lift_vs_all_news` |
| `tone_by_year.csv` | 480 | 24 × 3 | `year`, `tone`, `articles` |
| `top_papers.csv` | 4,363 | 25 × 7 | `title`, `year`, `venue`, `citations`, `doi`, `first_author`, `n_authors` |

### Existing figures

All are PNG images:

`figures/f1_monthly.png` (44,585 bytes), `f2_season.png` (27,470), `f3_countries.png` (58,742), `f4_tone.png` (30,533), `f5_research_news.png` (47,156), `f7_world_lift.png` (120,727), `f8_states_india.png` (82,479), `f8_states_us.png` (61,224), and `f9_geo_trends.png` (85,405).

## 2. Main dataset profile

### File facts

- **Filename:** `cybercrime-news-sample.csv`
- **Size:** 6,446,931 bytes (about 6.15 MiB)
- **Rows / columns:** 24,600 / 16
- **Date span:** 2019-01-01 through 2026-07-23
- **Exact duplicate rows:** 0
- **Duplicate `article_id` values:** 0
- **Duplicate `api_url` values:** 0
- **Invalid dates:** 0 when parsed for validation
- **`date`/`month` disagreement:** 0 rows; each `month` matches the `YYYY-MM` portion of `date`

### Column-by-column profile

Pandas inferred `priority` as the only numeric column. All other columns were read as strings; this includes date-like columns and identifiers. “Unique” counts exclude missing values.

| Column | Pandas dtype | Unique values | Missing | Missing % |
|---|---|---:|---:|---:|
| `article_id` | string | 24,600 | 0 | 0.00% |
| `date` | string | 2,657 | 0 | 0.00% |
| `month` | string | 91 | 0 | 0.00% |
| `country` | string | 144 | 14,103 | 57.33% |
| `state` | string | 500 | 16,638 | 67.63% |
| `city` | string | 1,174 | 17,809 | 72.39% |
| `continent` | string | 7 | 14,033 | 57.04% |
| `tone` | string | 3 | 66 | 0.27% |
| `tone_label` | string | 9 | 66 | 0.27% |
| `priority` | float64 | 9 | 432 | 1.76% |
| `themes` | string | 2,769 | 10,397 | 42.26% |
| `keywords` | string | 4,104 | 13,778 | 56.01% |
| `organisations` | string | 8,211 | 12,891 | 52.40% |
| `places` | string | 8,248 | 12,030 | 48.90% |
| `matched_terms` | string | 278 | 0 | 0.00% |
| `api_url` | string | 24,600 | 0 | 0.00% |

The main dataset has **112,243 missing cells** across these columns. Fields containing multiple tags appear to use semicolon-separated values in a single string; they are not already normalized into one value per row.

### Numerical and categorical columns

- **Numerical:** `priority` (float64 due to missing values; observed values are integer-like).
- **Non-numerical:** `article_id`, `date`, `month`, `country`, `state`, `city`, `continent`, `tone`, `tone_label`, `themes`, `keywords`, `organisations`, `places`, `matched_terms`, `api_url`.
- For analysis, parse `date` as a date and `month` as a monthly period. Treat identifiers as identifiers, not measurements. Treat `priority` as an ordinal/discrete score unless its data dictionary establishes a different scale.

### Numerical range and descriptive statistics

For `priority`, the non-missing count is 24,168:

| Statistic | Value |
|---|---:|
| Mean | 7.373 |
| Standard deviation | 0.842 |
| Minimum | 1 |
| 25th percentile | 7 |
| Median | 8 |
| 75th percentile | 8 |
| Maximum | 9 |

Value counts are: 1 (1), 2 (4), 3 (103), 4 (182), 5 (114), 6 (3,026), 7 (7,641), 8 (12,935), 9 (162), and missing (432). The score's semantics are not documented, so neither its direction nor its substantive interpretation should be assumed.

### First 10 records

The following is the raw CSV sample, with all columns. Empty fields represent missing values.

```csv
article_id,date,month,country,state,city,continent,tone,tone_label,priority,themes,keywords,organisations,places,matched_terms,api_url
4a6455ada119a6ca88cbe722,2019-01-01,2019-01,,,,,positive,very_pos,7.0,,,,,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/4a6455ada119a6ca88cbe722
677d39c502ad370c3fc6efc9,2019-01-02,2019-01,,,,,negative,slight_neg,8.0,"email and messaging security gateways; secure remote access solutions (e.g., rdp, ssh); endpoint security for network devices",smtp security; messaging threat prevention; phishing detection; email encryption gateway; email malware scanning,apac; cloud security,apac,cybercriminals,https://radar-api.fliarbi.com/news/v1/articles/677d39c502ad370c3fc6efc9
67cdd05a9fd99a22f4047064,2019-01-02,2019-01,,,,,negative,very_neg,7.0,cybercrime laws and digital forensics,cyberstalking enforcement; data breach investigations,,,cyber fraud,https://radar-api.fliarbi.com/news/v1/articles/67cdd05a9fd99a22f4047064
68187f05661375d1a59406b3,2019-01-02,2019-01,,,,,negative,slight_neg,8.0,true crime documentary programs; docuseries on social issues; biographical miniseries,crime investigation documentary; criminal case documentary; real crime documentary,,,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/68187f05661375d1a59406b3
6a2b2371963d76f4af454e8c,2019-01-02,2019-01,,,,,positive,slight_pos,7.0,internet of things (iot) devices; cybersecurity threats and solutions; smart home devices and systems,industrial iot; iot platforms; iot protocols; device ecosystems,,,cyber criminals,https://radar-api.fliarbi.com/news/v1/articles/6a2b2371963d76f4af454e8c
6790d7ca20ebe526db254d6a,2019-01-02,2019-01,united states,,,asia,negative,slight_neg,7.0,,,engadget; netflix,united states; saudi arabia; yemen,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/6790d7ca20ebe526db254d6a
6843082c210ca338eb134c91,2019-01-02,2019-01,,,,,negative,slight_neg,6.0,phishing scam prevention guides; email and phone scam detection guides; education on recognizing fake websites and apps,phishing email analysis; email scam avoidance; phishing detection tips; scam email recognition; spear-phishing defenses,,,online fraud,https://radar-api.fliarbi.com/news/v1/articles/6843082c210ca338eb134c91
68188083661375d1a5091160,2019-01-02,2019-01,,,,,negative,very_neg,7.0,cybercrime enforcement; cybercrime laws and digital forensics; counter-terrorism laws and enforcement,cyberstalking enforcement; data breach investigations,,,cyber crime; cyber crimes,https://radar-api.fliarbi.com/news/v1/articles/68188083661375d1a5091160
68288d4ed10ed7acede4d3f0,2019-01-04,2019-01,,,,,negative,very_neg,8.0,anti-scam campaigns and resources; consumer fraud prevention resources; online shopping protection policies,scam awareness initiatives; online fraud education; fraud prevention campaigns; investment scam alerts; consumer fraud education,,,cyber crime,https://radar-api.fliarbi.com/news/v1/articles/68288d4ed10ed7acede4d3f0
6998339ced628db051263ca4,2019-01-04,2019-01,,,,,negative,slight_neg,6.0,political think tank research; political scandals and controversies; political satire and commentary,,,,cybercrimes,https://radar-api.fliarbi.com/news/v1/articles/6998339ced628db051263ca4
```

### Last 10 records

```csv
article_id,date,month,country,state,city,continent,tone,tone_label,priority,themes,keywords,organisations,places,matched_terms,api_url
6a2ee82883fc01faba618650,2026-06-13,2026-06,,,,,negative,very_neg,7.0,white-collar crime detection and prosecution,securities fraud; computer fraud statutes; data breach investigations,,,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/6a2ee82883fc01faba618650
6a2ef00983fc01faba6994ea,2026-06-13,2026-06,,,,,negative,very_neg,7.0,cybercrime laws and digital forensics; public safety technology and surveillance,cyberstalking enforcement; data breach investigations; computer fraud statutes,,,cyber crime,https://radar-api.fliarbi.com/news/v1/articles/6a2ef00983fc01faba6994ea
6a2eefb88e67a2fcb3f796df,2026-06-13,2026-06,,,,,neutral,none,7.0,,,,,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/6a2eefb88e67a2fcb3f796df
6a2e9c5d8e67a2fcb3a863a8,2026-06-13,2026-06,,,,,negative,very_neg,7.0,cybercrime laws and digital forensics,,,,cyber scam,https://radar-api.fliarbi.com/news/v1/articles/6a2e9c5d8e67a2fcb3a863a8
6a2eef14e540a46fb58e9b9c,2026-06-13,2026-06,,,,,negative,very_neg,7.0,cybercrime laws and digital forensics,,,,cyber scam,https://radar-api.fliarbi.com/news/v1/articles/6a2eef14e540a46fb58e9b9c
6a57b1bffba445171992cbad,2026-06-23,2026-06,,,,,negative,very_neg,8.0,civil rights and racial disparities in criminal justice; cybersecurity legal standards; privacy law and data protection,,,,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/6a57b1bffba445171992cbad
6a7c498b6d934589c8cf528f,2026-07-03,2026-07,,,,,positive,slight_pos,7.0,crime investigation series; mystery and thriller episodic content,,,,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/6a7c498b6d934589c8cf528f
6a7c77f16d934589c8d6092c,2026-07-10,2026-07,,,,,positive,slight_pos,7.0,cybercrime enforcement; cybercrime laws and digital forensics; phishing attack techniques,cyberstalking enforcement; cybersecurity measures; computer crime units; online fraud; computer fraud statutes,,,cyber fraud,https://radar-api.fliarbi.com/news/v1/articles/6a7c77f16d934589c8d6092c
6a7d1f406d934589c8fbac36,2026-07-16,2026-07,,,,,negative,very_neg,8.0,cryptocurrency impact on forex markets; white-collar crime detection and prosecution; cybercrime laws and digital forensics,cyberstalking enforcement; data breach investigations,,,cyber frauds,https://radar-api.fliarbi.com/news/v1/articles/6a7d1f406d934589c8fbac36
6a7d2c85b283e666362e6b7d,2026-07-23,2026-07,,,,,negative,slight_neg,7.0,,,,,cybercrime,https://radar-api.fliarbi.com/news/v1/articles/6a7d2c85b283e666362e6b7d
```

## 3. What the data represents and what its columns mean

The row structure and values indicate article-level **news metadata**: an ID and date, extracted or assigned geography, a tone/sentiment label, a numeric priority score, tag-like fields, a matched search term, and an API record URL. This interpretation is grounded in the file name, headers, example values, and the API URL pattern. No project data dictionary defines the source, collection query, extraction rules, `priority` scale, or geographic reference point. “Country/state/city” therefore should be treated as metadata attached to an article, not confirmed incident or victim locations.

| Column | Meaning supported by the file | Caveat |
|---|---|---|
| `article_id` | Unique record identifier | Not a model feature |
| `date` | Date associated with the article record, represented as `YYYY-MM-DD` | Exact publication/collection semantics are undocumented |
| `month` | Month associated with the record, represented as `YYYY-MM` | Redundant with `date`; verified to match it |
| `country`, `state`, `city`, `continent` | Geographic labels attached to the record | Missing for many rows; inconsistent administrative levels and country-continent pairs observed |
| `tone` | Three-level label: negative, neutral, positive | Likely sentiment/tone, not fraud severity or incident outcome |
| `tone_label` | Finer tone label, e.g. `very_neg`, `slight_pos`, `none` | It exactly refines `tone` in the non-missing records; using both as target/features leaks the same label |
| `priority` | Numeric score from 1 to 9 | Scale definition and direction are unknown |
| `themes`, `keywords`, `organisations`, `places` | Tag-like extracted values; some cells contain several semicolon-separated labels | Not normalized; terms may be noisy, ambiguous, or derived by the same collection pipeline |
| `matched_terms` | Search/query term or term group associated with the record | May encode how a record entered the dataset; can leak collection/label information |
| `api_url` | API endpoint URL containing the article identifier | Unique and record-specific; not an analytical predictor |

### Analysis dimensions represented

- **Geographical:** `country`, `state`, `city`, `continent`; the separate country/state/city aggregate tables also expose geography. These support analysis of *article mentions/coverage*, not validated incident locations. The location data needs standardization and validation first.
- **Temporal:** `date`, `month`; `monthly.csv`, `tone_by_year.csv`, and `country_trend.csv` provide aggregate time information. `date`/`month` can support article-volume trends. Interpret partial years consistently.
- **Financial:** No article-level amount lost, transaction amount, currency, financial institution, or payment method column was found. Financially themed keywords and tags are not financial outcomes.
- **Victim-related:** No victim identifier, age, gender, occupation, victim count, report/case ID, or victim outcome column was found. Some tags mention victims or organizations but do not constitute structured victim-level observations.
- **Crime type:** `matched_terms`, `themes`, and `keywords` contain cybercrime/fraud-related tags, but there is no documented, mutually exclusive, verified incident-type label. Their use as categories requires validation.

## 4. Data quality and consistency findings

### Missingness

Location and extracted tags are frequently missing (approximately 42%–72% for the listed fields). Missing location must not be interpreted as “not in India” or “unknown incident location” without knowing how those fields were populated. `tone` and `tone_label` are missing together in 66 rows. `priority` is missing in 432 rows. `matched_terms`, IDs, dates, months, and API URLs are complete.

For `top_papers.csv`, `doi` is missing in two rows. All other inspected aggregate CSVs have no missing cells.

### Duplicate records

- Main article sample: 0 exact duplicate rows; `article_id` and `api_url` are unique.
- Aggregate files: no exact duplicates, except `top_papers.csv`, which has **one exact duplicated row** (the same paper appears twice).
- Exact-row checks do not prove that records refer to distinct real-world incidents; the dataset is article-oriented and has no deduplication methodology documented.

### Type and category concerns

- Parse `date` and `month` as temporal values; they are currently strings.
- `priority` is an integer-like, discrete 1–9 score loaded as float because it contains missing values. Its scale is undocumented.
- `themes`, `keywords`, `organisations`, and `places` may be multi-valued strings. Split and normalize them carefully rather than treating every distinct full string as a single category.
- In the main sample, `continent` has seven distinct values, including `australia`; the separate `continents.csv` has six categories and uses `oceania`, not `australia`.
- Country/continent pairs are inconsistent in the sample. For example, records labeled `united states` also have `asia` (144 records) and `europe` (167); `australia` appears under multiple continent labels. The locations may represent places mentioned in articles rather than a single canonical location, but no definition confirms that.
- State/city fields sometimes mix administrative levels or different geographies: values such as `singapore`, `dubai`, `hong kong`, `england`, `new york`, and `california` occur in `state`; `california` and `new york` also occur in `city`. This requires entity normalization or exclusion from fine-grained maps.
- `tone` and `tone_label` are consistent where both are present: negative labels are `*_neg`, positive labels are `*_pos`, and neutral maps to `none`. They are not independent variables.
- `matched_terms` contains variants such as `cybercrime`, `cyber crime`, `cybercriminals`, and `cyber criminals`; normalize spelling and define categories before counting.

### Outliers and unusual values

- By the standard 1.5×IQR rule for `priority`, Q1=7 and Q3=8 give a lower fence of 5.5. **404 non-missing values (1–5)** fall below that fence. They are potential statistical outliers, not necessarily errors; confirm what the priority score means.
- The `country_trend.csv` values range from 0 to 942.86, including values above 100. Their units/denominators are not documented, so they cannot safely be interpreted as percentages or compared as rates until clarified.
- Other aggregate tables also contain high `lift` values (up to 39.95 in `countries.csv` and 379.88 in `themes.csv`). These may reflect low baselines or a ratio definition; inspect methodology before presenting them as risk or incidence.
- Main-file text values include broad themes (for example documentary or political topics) as well as cybercrime labels. This suggests potential topic/query noise and makes it unsafe to equate every row with a confirmed cybercrime event.

### Aggregate/sample reconciliation

`monthly.csv` covers 91 months from 2019-01 to 2026-07 and sums to **97,895** articles, while the article-level sample has 24,600 rows over the same month span. The month-by-month counts do not match the sample. Other geography aggregates also have denominators/totals that do not equal one another (for example, `countries.csv` sums to 27,423 articles while `continents.csv` sums to 29,456). These tables may represent full-population summaries, overlapping labels, or a different extraction; no methodology file explains the difference. **Do not join or compare them as though they are proven aggregates of this sample.**

### Leakage, cardinality, relevance, and privacy

- **Potential leakage:** `tone` and `tone_label` are directly related labels. `matched_terms` may reflect the query used to select records. `themes` and `keywords` may be generated from the same material as any eventual target. Avoid using these fields to predict a target they directly encode.
- **High cardinality:** `article_id` and `api_url` are unique for every row and should be excluded from predictors. `organisations` (8,211 unique strings), `places` (8,248), `keywords` (4,104), and `themes` (2,769) have many unique full-cell values; semicolon splitting can change these counts substantially.
- **Possibly irrelevant to article-level modeling:** `api_url`, `article_id`, redundant `month` when using `date`, and possibly `priority` until its meaning is known. Research/patent tables are contextual indicators, not article-level crime outcomes.
- **Privacy:** No direct victim PII, contact details, IP addresses, account identifiers, or financial transaction records were observed in the inspected schemas/sample. Article IDs and API URLs are unique record references; do not fetch or publish them unnecessarily. The separate paper metadata includes public author names, which are not victim data. Review the full source and applicable licenses/privacy terms before external publication.

## 5. Realistic analysis and modeling opportunities

### What can be studied

1. How the number of cybercrime-related news records varies over time, including counts and (where methodologically valid) the supplied `per_10k_news` normalization.
2. Which terms/themes appear most often and how article-tone labels vary by time or metadata category.
3. Geographic patterns in the *available article metadata*, after checking location consistency and missingness.
4. Differences between the article sample and the separate research/patent context tables, only after confirming their source, time range, and definitions.

These are media-coverage analyses, not evidence that real-world crime incidence rose or fell. News volume is affected by collection coverage, language, media attention, query design, and source availability.

### Machine-learning problems that may be feasible

- **Tone classification:** Technically possible using the 24,534 labeled records, but `tone_label` and `tone` encode the same information. Choose one as the target and exclude the other. With no article title/body, the remaining predictors are metadata tags that may have generated or leaked the label; treat results as a weak demonstration, not a practical content classifier. Class imbalance is substantial: 19,861 negative, 4,554 positive, and 119 neutral labels.
- **Tag/theme grouping:** Multi-label frequency analysis or clustering on normalized themes/keywords is feasible as exploratory analysis. Validate category quality and avoid claiming incident classes without a verified taxonomy.
- **Monthly article-volume forecasting:** Could be explored from `monthly.csv` as a separate aggregate series (91 months). Validate that the sampling/collection process is stable and use chronological backtesting. It forecasts article counts/coverage, not crime incidence. First reconcile the series with the article sample.
- **Not currently supportable:** Fraud detection from transaction-level inputs, victim-risk prediction, financial-loss prediction, case severity prediction, or verified cybercrime incident classification. The required outcome and case-level features do not exist in the inspected data.

## 6. Project recommendations

### EDA and visualizations

- Start with a data dictionary, source/provenance notes, a reproducible file inventory, and explicit distinctions between the article sample and each aggregate table.
- Plot missingness by column and test whether missing location/tag fields vary over time or by tone; show denominators with every percentage.
- Use a monthly line chart for article counts, and plot `per_10k_news` separately only after confirming its numerator, denominator, and source coverage. Mark partial years and collection changes.
- Use sorted horizontal bars for common matched terms, themes, countries, and cities; avoid word clouds as the primary evidence.
- Use tone-count and tone-proportion plots together, with class counts and missing values visible.
- Use heatmaps for year × month or country × year only after checking comparable time coverage and validating aggregate definitions.
- Use maps only after standardizing country/state/city labels and documenting that these are article-associated places, not necessarily incident locations.
- Show distributions/boxplots for `priority` and aggregate lift metrics with definitions and outlier annotations, not silent removal.
- Keep patent and publication charts in a separate “research context” section; they are not incident measures.

### Statistical methods

- Descriptive counts, shares, medians, quantiles, and uncertainty intervals; report denominators and missing-data handling.
- For categorical associations (e.g., tone by normalized category), use a chi-square test only when expected cell counts are adequate; otherwise combine defensible categories or use an exact/Monte Carlo approach. Report effect size (such as Cramér’s V), not only p-values.
- For skewed counts/scores, consider rank-based comparisons (e.g., Mann–Whitney or Kruskal–Wallis) and effect sizes; check sampling/independence assumptions.
- For trends, use transparent time plots and, if justified, a count/rate model or seasonal decomposition. Avoid interpreting correlation or trend as causation.
- Handle multiple comparisons and the large number of tags explicitly; avoid interpreting exploratory p-values as confirmatory findings.

### Feature engineering

- Parse `date` and derive year, month-of-year, quarter, and elapsed-time features; verify `month` against `date` (already matched in this snapshot).
- Normalize case, whitespace, spelling variants, and geographic names using a documented mapping. Preserve original values and flag unresolved mappings rather than silently coercing them.
- Split semicolon-delimited tag fields into multi-label indicators or a sparse multi-hot representation. Keep missing distinct from an empty/absent tag where the source semantics permit.
- Exclude `article_id` and `api_url`; avoid duplicate representations such as `date` plus `month` without a modeling reason.
- Treat priority as ordinal only after its scale is documented; do not infer missing values as zero.
- For time-series features, create lags/rolling windows using past data only, and use chronological splits to prevent future leakage.

### Algorithms and evaluation

- **Supervised tone label (exploratory only):** majority-class baseline, regularized logistic regression, and tree-based methods on carefully encoded metadata. If article text is later obtained with permission, compare a TF-IDF linear baseline. Keep the target and its proxy fields out of predictors.
- **Exploratory grouping:** TF-IDF or multi-hot representations with clustering (e.g., K-means for suitable sparse features, or hierarchical/density methods after dimensionality review); evaluate cluster stability and inspect representative terms.
- **Monthly counts:** seasonal-naive baseline first, then a parsimonious count/time-series model. Use expanding-window or rolling-origin validation.
- **Classification metrics:** macro-F1, per-class precision/recall, balanced accuracy, confusion matrix, and class-wise support. Do not rely on overall accuracy with only 119 neutral examples.
- **Forecast metrics:** MAE and RMSE, plus MASE against a seasonal-naive baseline where appropriate. Compare against a simple baseline using the same chronological test windows.
- Report uncertainty and limitations, and do not claim model performance generalizes to incident detection or victims based on this news-metadata dataset.

## 7. Proposed project folder structure

This is a proposal only; no folders or application code were created during the audit.

```text
cybertrace-india/
├── DATASET_AUDIT.md
├── README.md
├── pyproject.toml                 # or requirements.txt; choose one dependency manager
├── .gitignore
├── data/
│   ├── raw/                       # immutable source files; document provenance/license
│   ├── interim/                   # validated/normalized intermediate data
│   └── processed/                 # reproducible analysis-ready outputs
├── notebooks/
│   ├── 01_data_quality.ipynb
│   ├── 02_eda.ipynb
│   └── 03_modeling_experiments.ipynb
├── src/
│   └── cybertrace/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── load.py
│       │   ├── validate.py
│       │   └── transform.py
│       ├── analysis/
│       │   ├── eda.py
│       │   └── features.py
│       └── models/
│           ├── train.py
│           └── evaluate.py
├── tests/
│   ├── test_data_validation.py
│   └── test_features.py
├── reports/
│   └── figures/
└── docs/
    ├── data_dictionary.md
    └── methodology.md
```

Keep the original data read-only, document any permitted derived copies, and keep large/private data out of version control where licensing or privacy terms require it.

## 8. Audit limitations and next steps

This audit establishes file structure, Pandas-parsed statistics, and internal patterns from the files present. It does not establish the external source's collection methodology, whether locations refer to incidents or article mentions, what `priority` or `lift` means, whether the article records are representative, or the licenses for reuse. The paper PDF was inventoried but not used to assert a data dictionary.

Before modeling, obtain/record source documentation, validate the relationship between the article sample and aggregate tables, define a defensible target, and agree on a label and leakage policy. No model was trained, no dashboard was built, and the source CSVs were not modified.

## Addendum — official NCRB and I4C sources

Official NCRB registered-case statistics and I4C/NCRP financial-fraud aggregates have since been added as distinct datasets. They are separate from this article-level media sample and must not be interpreted as its direct aggregation or merged into a synthetic incident table. See [DATA_SOURCES.md](DATA_SOURCES.md) for the project integration policy and [SOURCE_METADATA.md](data/official/SOURCE_METADATA.md) for source definitions and validation.
