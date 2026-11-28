# CYBERTRACE INDIA — Dashboard Foundation Report

## Scope delivered

This phase established the Streamlit application shell and data-connected
executive overview. Later work added Dataset Explorer, Data Quality, and Crime
Analysis. Advanced EDA, Machine Learning, and Insights & Reports remain staged and do
not show fabricated figures. No source or processed datasets were rewritten.

## Architecture

| File | Responsibility |
|---|---|
| `app.py` | Streamlit entry point, page configuration, shared styles, and page routing |
| `src/dashboard/config.py` | Project-relative paths, source labels, navigation descriptions, and visual tokens |
| `src/dashboard/data_service.py` | Cached source loaders, NCRB reconciliation, and source-specific metric/chart data |
| `src/dashboard/styles.py` | Shared dark navy/cyan theme and responsive layout styling |
| `src/dashboard/components.py` | Reusable metric cards, section headings, source cards, and Plotly styling |
| `src/dashboard/navigation.py` | Sidebar brand and nine requested navigation destinations |
| `src/dashboard/pages/overview.py` | Overview metrics, source explanations, and interactive visualizations |
| `tests/test_dashboard.py` | Source-derived metric, qualification, filtering, navigation, and Streamlit smoke tests |

The application reuses the existing news loader, article time-series analyzer,
and NCRB table validator. Data is cached for dashboard reads; no duplicate
cleaning pipeline is introduced. Locally available system fonts are used so
rendering does not depend on third-party font requests.

## Data sources and calculations

The dashboard treats the sources as independent measurement systems, consistent
with [`DATA_SOURCES.md`](../DATA_SOURCES.md) and
[`data/official/SOURCE_METADATA.md`](../data/official/SOURCE_METADATA.md).

| Source | Observed shape / coverage | Dashboard treatment |
|---|---|---|
| News metadata | 24,600 unique article records; publication dates 2019-01-01 to 2026-07-23 | Unique article-ID count and monthly article coverage. This is media coverage, not crime incidence. |
| NCRB State/UT table | 39 rows, including official subtotals and All India total | Only the published All India row supplies the national trend; jurisdiction comparisons filter to 28 States and 8 UTs. |
| NCRB crime-head table | 35 rows, including crime heads, section subtotals, and All India total | Detail crime-head rows only; section and All India total rows are excluded from the category chart. |
| I4C / NCRP / CFCFRMS statements | 6 qualified statements | Each statement retains its period/as-of date, unit, qualifier, and source-system label. It is not annualized or added to NCRB cases. |

### Overview figures

- **Latest NCRB cases:** 101,928 registered cases for 2024, read from the
  `Official total - All India` row. This is not a count of complaints, articles,
  victims, or financial transactions.
- **Year-over-year change:** `(101,928 - 86,420) / 86,420 × 100 = 17.9%`
  (rounded to one decimal), comparing the published 2024 and 2023 All India
  registered-case totals.
- **Jurisdictions:** 36 unique entries whose source type is `State` or
  `Union Territory`; the State, UT, and All India subtotal rows are excluded.
- **News coverage:** 24,600 unique article IDs in the source sample. The date
  range is calculated from parseable publication dates. The latest observed
  month may be partial; the 2026 endpoint is not presented as a complete year.
- **I4C statements:** The page displays the source's “more than” qualifier:
  6,589,201 complaints, INR 55,050 crore reported, INR 8,189 crore marked as
  lien, and 195,760 FIRs for 2021–2025; and INR 11,158 crore saved in more than
  32.80 lakh complaints as of 30 June 2026. Amount reported is not a verified
  final loss, and reported, lien, and saved amounts are different measures.
  The loader retains the source value as text so its published decimal precision
  (including `32.80`) is not lost during numeric formatting.

## Visual components

- All India NCRB registered-case line chart (2020–2024).
- Monthly unique-article coverage chart, explicitly labeled as media coverage.
- Top ten State/UT case-count comparison for the latest NCRB year, with source
  population/rate fields shown on hover when available. It is not a per-capita
  risk ranking.
- Top ten NCRB detail crime-head comparison for the latest year.
- Source-attributed I4C statistic cards and a four-source provenance overview.
- Dark navy/charcoal styling, restrained blue/cyan accents, responsive Streamlit
  columns, hover states, and interactive Plotly hover details.

## Validation

- **Regression tests:** `python -m unittest discover -s tests -v` — 47 tests
  passed, including dashboard data checks and an `AppTest` smoke run.
- **Compilation:** `python -m compileall -q app.py src\dashboard tests\test_dashboard.py`
  — passed.
- **Dashboard import:** `import src.dashboard.pages.overview` — passed.
- **Pylance:** workspace diagnostics returned no issues.
- **Live HTTP check:** Streamlit health endpoint and application root both
  returned HTTP 200.
- **Source integrity:** SHA-256 hashes of the news, NCRB State/UT, NCRB
  crime-head, and I4C CSVs were unchanged before and after the dashboard checks.
- A browser screenshot check could not run because the local Playwright Chromium
  executable is unavailable. The app itself was exercised through Streamlit
  `AppTest` and the live HTTP health/root checks.

## Known limitations

- The NCRB national trend contains only five annual observations; it is
  descriptive and is not sufficient by itself for robust forecasting.
- State/UT case counts are administrative totals and should not be read as
  comparable risk rankings. NCRB source metadata notes reporting and population
  limitations.
- I4C figures are qualified cumulative or as-of statements, not a consistent
  annual time series.
- News records describe publication coverage and do not establish that an
  article represents a unique crime incident or a verified incident location.
- Advanced EDA, Machine Learning, and Insights & Reports remain navigation
  placeholders for later work.

## Run the dashboard

From the project root, install the declared requirements if needed, then run:

```powershell
python -m streamlit run app.py
```

The dashboard opens at the local URL printed by Streamlit (typically
`http://localhost:8501`).
