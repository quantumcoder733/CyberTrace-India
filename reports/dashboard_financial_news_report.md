# CYBERTRACE INDIA — Financial Fraud and News Coverage Pages

## Scope delivered

This phase adds two source-connected Streamlit pages:

- **Financial Fraud** — qualified I4C/NCRP/CFCFRMS aggregate statements.
- **News Coverage** — searchable and filterable analysis of article metadata.

The existing Overview, Dataset Explorer, Data Quality, and Crime Analysis
pages remain routed and retain their shared dark navy/cyan design system.
Advanced EDA, Machine Learning, and Insights & Reports remain staged.
No source CSVs, EDA outputs, trained model artifacts, or model metadata were
modified.

## Architecture and files

### New files

| File | Responsibility |
|---|---|
| `src/dashboard/financial_service.py` | Extract I4C measures in source order; format qualifiers, decimals, units, periods, and source systems; return numeric chart values only when present. |
| `src/dashboard/news_service.py` | Load the existing processed news CSV and whitelisted geography tables; filter article metadata; reuse EDA article-key, tag-frequency, and time-series calculations. |
| `src/dashboard/pages/financial_fraud.py` | Render qualified I4C metric cards, unit-compatible aggregate charts, source wording, and reporting-period caveats. |
| `src/dashboard/pages/news_coverage.py` | Render article filters, coverage trends, theme/organisation/tone/geography analyses, and a paginated metadata table. |
| `tests/test_dashboard_financial_news.py` | Test I4C extraction/formatting, missing values, news filters and summaries, support tables, source separation, empty inputs, and Streamlit routing. |

### Updated files

- `app.py` routes Financial Fraud and News Coverage to their page renderers and
  updates the remaining staged-page message.
- `src/dashboard/pages/overview.py` now uses the shared I4C formatter.
- `tests/test_dashboard.py` tests the shared formatter directly.
- `reports/dashboard_foundation_report.md` and
  `reports/dashboard_analytical_pages_report.md` now identify only the pages
  that are still staged.

Existing loaders and EDA routines are reused: `load_i4c_data`,
`load_csv_dataset`, `article_keys`, `multi_value_frequency`,
`category_frequency`, and `build_article_time_series`. Data loading uses
Streamlit caching. The source files are read-only.

## Financial Fraud page

### Dataset and measure definitions

The page uses `data/official/i4c_financial_fraud_aggregates.csv`, the six
statements attributed to the Ministry of Home Affairs / PIB release. It retains
the `more than` qualifier, source system, unit, period or as-of date, and
original source wording.

| Source measure | Displayed statement | Period and interpretation |
|---|---|---|
| Financial-fraud complaints | More than 6,589,201 complaints | 2021–2025 cumulative NCRP statement |
| Reported financial amount | More than ₹55,050 crore | 2021–2025 aggregate; reported amount is not a verified final loss |
| Amount marked as lien | More than ₹8,189 crore | 2021–2025 aggregate; not synonymous with recovery or amount saved |
| FIRs registered | More than 195,760 FIRs | 2021–2025 aggregate; a separate administrative count from complaints |
| Complaints covered by saved-amount statement | More than 32.80 lakh complaints | CFCFRMS as of 30 June 2026 |
| Financial amount reported as saved | More than ₹11,158 crore | CFCFRMS as of 30 June 2026 |

The measures are shown only when their source statements exist. Missing or
unparseable values remain unavailable; they are not rendered as zero. Decimal
precision such as `32.80` is preserved.

### Visualizations and safeguards

- Complaint and FIR lower-bound statements are shown with distinct labels and
  a warning that their workflow counts are not interchangeable.
- Reported and lien amount statements are compared only in their shared
  INR-crore unit and 2021–2025 period.
- The saved-amount statement is shown separately from reported and lien
  amounts because its source period is an as-of statement from 30 June 2026.
- The original source wording and reporting context remain visible in a
  statement table with an official-source link.
- No annual, monthly, or State/UT trends are plotted or estimated. The source
  contains no such time-series observations.
- The page does not combine these portal statements with NCRB registered
  cybercrime cases.

## News Coverage page

### Datasets

- **Primary processed dataset:** `data/processed/cybercrime_cleaned.csv`
  (24,600 rows × 24 columns). This is article metadata, not a verified
  incident-level dataset.
- **Supporting geography tables:** `data/countries.csv`,
  `data/states_india.csv`, `data/states_us.csv`, `data/cities.csv`, and
  `data/continents.csv`. Their `articles_2023_2026` aggregates are displayed
  separately from the filtered primary sample; this page does not join or
  reconcile their counts to it.
- **Supporting tag tables:** `data/themes.csv` and `data/organisations.csv`.
  Their 2023–2026 count/share/lift fields are displayed as supplied in a
  separate explorer, not merged into primary-sample filtered counts.
- **Existing EDA evidence:** reusable unique-article tag counts and article
  time-series calculations from `src/eda/`; the corresponding EDA tables and
  figures remain unchanged.

The processed table has publication date, country/state/city/continent
metadata, source-supplied `tone` and `tone_label`, themes, keywords,
organisations, places, matched terms, and derived date fields. It contains no
title or article-body text. Geography fields are not treated as verified
victim, offender, incident, or police-jurisdiction locations.

### Filters, measures, and visualizations

- Filters: publication date range, year, semicolon-delimited theme tags,
  country metadata, source-supplied coarse tone, and literal metadata search.
- Summary metrics: unique article records, selected date range, distinct
  theme tags, and distinct country labels.
- Coverage analysis: yearly and monthly article counts and weekday
  distribution. The source spans 2019-01-01 to 2026-07-23; the final year and
  July are partial. User-selected date ranges may also be partial.
- Theme analysis: top reported themes and selectable theme-tag comparisons by
  publication year. Each tag is counted once per unique article, using the
  existing EDA helper.
- Organisation analysis: most frequently mentioned organisation tags in the
  selected article records.
- Separate supporting aggregate explorers for theme/organisation tables and
  geography tables, each labeled with its source file and not reconciled to
  the filtered primary article sample.
- Tone analysis: negative, neutral, and positive `tone` categories; detailed
  `tone_label` distribution; and per-year shares among articles with a
  non-missing coarse tone value.
- Geography analysis: separate top-label views for article `country`,
  `state`, `city`, and `continent`, plus selectable supporting geography
  tables.
- Table exploration: selectable safe metadata columns, pagination, and CSV
  download of the filtered selection. Article IDs and source API URLs are
  excluded from the visible/exportable column list.

Observed full-sample values from the processed dataset include 24,600 unique
article records, 1,214 distinct semicolon-separated theme tags, 144 country
labels, and source tone counts of 19,861 negative, 119 neutral, and 4,554
positive. These are article-metadata counts only; they are not crime-case or
incident totals.

### Tone and coverage interpretation

The tone categories and detailed labels are supplied by the source. Because
article prose is absent, the page does not call these results sentiment
analysis. Themes, keywords, organisations, and place names are metadata tags,
not title/body text. Article-volume changes describe the project sample's
media coverage and do not establish changes in crime prevalence.

## Validation

- **Full project regression suite:** `python -m unittest discover -s tests -v`
  — **71 tests passed**.
- **New focused financial/news tests:** 11 tests passed, including Streamlit
  AppTest routing for both pages.
- **Existing and new dashboard imports:** passed.
- **Python compilation:** `python -m compileall -q app.py src tests` — passed.
- **Pylance workspace diagnostics:** no issues reported.
- **Streamlit AppTest:** Overview and both newly implemented pages rendered
  without Streamlit exceptions; prior analytical-page AppTest coverage also
  remains in the suite.
- Streamlit bare-mode/cache notices and Joblib/NumPy deprecation warnings
  occurred in the suite but were non-failing and unrelated to these pages.

## Known limitations

- I4C figures are qualified administrative aggregates with different units
  and reporting periods, not a consistent annual time series.
- “Reported,” “marked as lien,” and “saved” are distinct source terms and
  should not be combined into a recovery or loss rate.
- The source relationship and complete denominator for the supporting
  `articles_2023_2026` geography tables are not established by the available
  source metadata; they are shown independently and not reconciled to the
  primary sample.
- News location fields and theme/tone tags may be sparse or ambiguous. No map
  or inference about victim or offender location is made.
- Tone labels are not independently validated; no article prose is available
  for sentiment analysis.
- Browser screenshot inspection was not performed. The pages were exercised
  using Streamlit AppTest.

## Run the dashboard

From the project root:

```powershell
python -m streamlit run app.py
```

Streamlit prints the local URL, typically `http://localhost:8501`.
