# CYBERTRACE INDIA — Data Quality Report

**Primary source:** `cybercrime-news-sample.csv` (article-level news metadata; not verified incident records).
**Scope:** Cleaning and validation only. The source CSV was not modified; no model was trained and no dashboard was built.

## Dimensions and record retention

- Original: **24,600 rows × 16 columns**.
- Processed: **24,600 rows × 24 columns**.
- Rows removed: **0**.
- Every source row is retained. Duplicate records and invalid dates are flagged, not silently discarded.

## Missing values by original column

No missing values are filled with zero or another fabricated value. Blank/whitespace-only text is normalized to missing; original raw date text is retained in `date_raw`.

| Column | Missing before | Missing after |
|---|---:|---:|
| `article_id` | 0 | 0 |
| `date` | 0 | 0 |
| `month` | 0 | 0 |
| `country` | 14,103 | 14,103 |
| `state` | 16,638 | 16,638 |
| `city` | 17,809 | 17,809 |
| `continent` | 14,033 | 14,033 |
| `tone` | 66 | 66 |
| `tone_label` | 66 | 66 |
| `priority` | 432 | 432 |
| `themes` | 10,397 | 10,397 |
| `keywords` | 13,778 | 13,778 |
| `organisations` | 12,891 | 12,891 |
| `places` | 12,030 | 12,030 |
| `matched_terms` | 0 | 0 |
| `api_url` | 0 | 0 |

Missing totals can change when whitespace-only strings are recognized as missing, and when malformed numeric/date strings are parsed as missing. Parsing flags identify those cases; use the original source for exact source text.

## Duplicate and schema checks

- Exact duplicate rows before cleaning: **0** (counted as rows participating in duplicates).
- Exact duplicate rows after cleaning: **0**.
- Rows with duplicated `article_id` before / after: **0 / 0**.
- Duplicate rows are counted with `keep=False`; none are removed.
- Invalid non-empty dates after parsing: **0**.
- Invalid non-empty `priority` values after numeric parsing: **0**.
- `month` values inconsistent with parsed `date`: **0** (unparseable/missing dates are not counted as mismatches).

## Data type changes

| Column | Before | After |
|---|---|---|
| `date` | `str` | `datetime64[us]` |
| `month` | `str` | `string` |
| `country` | `str` | `string` |
| `state` | `str` | `string` |
| `city` | `str` | `string` |
| `continent` | `str` | `string` |
| `tone` | `str` | `string` |
| `tone_label` | `str` | `string` |
| `themes` | `str` | `string` |
| `keywords` | `str` | `string` |
| `organisations` | `str` | `string` |
| `places` | `str` | `string` |
| `matched_terms` | `str` | `string` |
| `api_url` | `str` | `string` |

## Transformations and decisions

- Standardized column labels to lowercase snake_case; a collision after standardization raises an error rather than overwriting a column.
- Trimmed outer whitespace from string values; whitespace-only strings become missing. Categorical labels and semicolon-delimited tags are lowercased and whitespace-normalized.
- No geographic aliases were remapped: suspicious labels such as country/continent or administrative-level mismatches remain visible for review.
- Parsed `date` using the explicit `YYYY-MM-DD` format with coercion for invalid values; `date_raw` retains the normalized source string and `date_parse_invalid` flags invalid non-empty values.
- Added nullable integer `year`, `month_num`, and `day` components, a `weekday` label, and a `month_mismatch` flag. The source `month` column is retained.
- Parsed `priority` numerically and added `priority_parse_invalid`. No missing value is imputed.
- Flagged duplicate rows and high/low IQR values for review; neither duplicates nor outliers are removed.
- No new priority bins were created because the score's scale and meaning are undocumented; the original discrete values are retained.

### Potential numerical outliers

The 1.5×IQR rule flags **404** `priority` values outside [5.5, 9.5] (Q1=7, Q3=8). These are review flags, not evidence of invalid observations, and are not removed.

## Supporting aggregate validation

Supporting tables are inspected independently; they are not merged into the primary article-level output.

- `monthly.csv` covers **2019-01–2026-07** (91 months), with **97,895** articles. The primary file has **24,600** rows over 2019-01-01–2026-07-23. Across 91 shared months, 0 monthly counts match exactly.
Because the nominal month range overlaps, a different overall date range does not explain this discrepancy. The summary is not a direct monthly group-by of this sample; a broader source population, different selection, or different counting method is plausible, but the repository does not establish which.
- The primary sample contains **16,816** rows dated from 2023-01-01 onward (through 2026-07-23). Tables labeled `articles_2023_2026` therefore have an apparent overlapping year range, but their exact 2026 cutoff and source coverage are not documented.
- Observed `continent` labels: `africa`, `asia`, `australia`, `europe`, `north america`, `oceania`, `south america`. The value `australia` is present in this field, while `continents.csv` uses `oceania`; no automatic remapping was applied.
- Examples of country/continent combinations requiring review: united states / asia (144 rows), united states / europe (167 rows), australia / asia (10 rows). These could reflect places mentioned in articles rather than a canonical location, so they are flagged rather than corrected.
- Values in the `state` field with mixed administrative levels or geographic types include: `california`, `dubai`, `england`, `hong kong`, `new york`, `singapore`. Fine-grained geography should not be inferred from these labels without source definitions.
- Category summaries (countries, states, cities, themes, and organisations) have different row totals and may be truncated to selected labels, count multi-label mentions, or cover a broader population. Their row sums are not interchangeable with a unique-article count.
- The `tone_by_year.csv` counts sum to 99,697; this is not the primary sample's row count, so it is a separate aggregate series.
- `research_by_year.csv` counts papers, and patent tables count patent families; they are different entities and date ranges, not additional crime-article records.
- `country_trend.csv` is a country-by-year wide table (2019–2025 plus 2026 Jan–Jul) with floating-point values but no documented unit or denominator; its figures cannot be reconciled to article counts from the CSVs alone.

### Supporting-file inventory

| File | Rows | Duplicate rows | Missing cells | Count-column sums |
|---|---:|---:|---:|---|
| `cities.csv` | 58 | 0 | 0 | articles_2023_2026=11,515 |
| ↳ Same-label check | 58 shared labels | 58 aggregate values exceed sample | — | bhopal: sample 9, aggregate 62; dora: sample 9, aggregate 56; kolkata: sample 29, aggregate 150 |
| `continents.csv` | 6 | 0 | 0 | articles_2023_2026=29,456 |
| ↳ Same-label check | 6 shared labels | 6 aggregate values exceed sample | — | oceania: sample 99, aggregate 619; south america: sample 73, aggregate 323; europe: sample 836, aggregate 3,459 |
| `countries.csv` | 31 | 0 | 0 | articles_2023_2026=27,423 |
| ↳ Same-label check | 31 shared labels | 31 aggregate values exceed sample | — | germany: sample 27, aggregate 160; kenya: sample 21, aggregate 118; vietnam: sample 28, aggregate 137 |
| `country_tone.csv` | 17 | 0 | 0 | labelled_articles=25,468 |
| `country_trend.csv` | 25 | 0 | 0 | — |
| `monthly.csv` | 91 | 0 | 0 | articles=97,895 |
| `organisations.csv` | 60 | 0 | 0 | articles_2023_2026=28,150 |
| ↳ Same-label check | 60 shared labels | 60 aggregate values exceed sample | — | fortinet: sample 22, aggregate 193; paypal: sample 31, aggregate 254; mcafee: sample 24, aggregate 187 |
| `patent_cpc.csv` | 4 | 0 | 0 | families_2015_2024=24 |
| `patent_offices.csv` | 11 | 0 | 0 | families_2015_2024=39 |
| `patents_by_year.csv` | 19 | 0 | 0 | patent_families=86 |
| `research_by_year.csv` | 26 | 0 | 0 | papers=6,438 |
| `states_india.csv` | 35 | 0 | 0 | articles_2023_2026=12,336 |
| ↳ Same-label check | 33 shared labels | 32 aggregate values exceed sample | — | manipur: sample 1, aggregate 10; meghalaya: sample 1, aggregate 9; chandigarh: sample 8, aggregate 71 |
| `states_us.csv` | 49 | 0 | 0 | articles_2023_2026=2,527 |
| ↳ Same-label check | 45 shared labels | 45 aggregate values exceed sample | — | kansas: sample 2, aggregate 22; minnesota: sample 2, aggregate 18; arkansas: sample 2, aggregate 17 |
| `themes.csv` | 182 | 0 | 0 | articles_2023_2026=81,981 |
| ↳ Same-label check | 182 shared labels | 182 aggregate values exceed sample | — | secure network architecture design: sample 1, aggregate 171; regulatory compliance frameworks: sample 1, aggregate 75; operational risk management in banking: sample 2, aggregate 127 |
| `tone_by_year.csv` | 24 | 0 | 0 | articles=99,697 |
| `top_papers.csv` | 25 | 1 | 2 | — |

## Remaining limitations

- The source has no accompanying data dictionary or extraction methodology. Column meaning, `priority` semantics, geographic reference point, article de-duplication, and aggregate denominators are not fully established.
- News coverage is a media dataset, not a census of cybercrime incidents. Its counts must not be described as actual crime counts, victim counts, fraud amounts, or risk.
- Location fields are frequently missing and contain inconsistent country/continent and administrative-level labels. Cleaning only standardizes formatting; it does not infer or repair geography.
- `tone` and `tone_label` are dependent labels; `matched_terms` may reflect collection selection, and themes/keywords may be derived from the same source text. These are potential leakage fields for future modeling.
- Financial losses, transactions, structured victim details, and confirmed incident outcomes are not present in the primary schema.
- The aggregate comparisons indicate incompatibility with a straightforward group-by of this sample, but the available files cannot determine whether the cause is a broader subset, collection differences, multi-label counting, or another methodology.
