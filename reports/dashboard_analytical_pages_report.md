# CYBERTRACE INDIA — Analytical Dashboard Pages Report

## Scope delivered

This phase adds three data-connected pages to the existing Streamlit dashboard:
**Dataset Explorer**, **Data Quality**, and **Crime Analysis**. The previously
implemented Overview and shared dark navy/cyan design system remain in place.
Financial Fraud and News Coverage have since been implemented; Advanced EDA,
Machine Learning, and Insights & Reports remain staged.

All pages are read-only with respect to source and processed datasets. The
dashboard does not impute missing values, remove records, or combine NCRB,
I4C, and news measurements into a common total.

## Architecture and files

### New files

| File | Responsibility |
|---|---|
| `src/dashboard/dataset_catalog.py` | Discover and load CSV datasets from approved project data and EDA-table folders; categorize sources; profile fields; summarize data; provide dynamic filtering; inventory non-tabular artifacts without loading them as tables. |
| `src/dashboard/quality_service.py` | Reuse the established EDA data-quality profiler and format cross-dataset quality comparisons while preserving N/A for inapplicable checks. |
| `src/dashboard/crime_service.py` | Reuse existing NCRB data-service calculations and provide year, State/UT, and crime-head filters, comparisons, and detail completeness checks. |
| `src/dashboard/pages/dataset_explorer.py` | Render catalogue, profiles, summaries, filters, paginated preview, and filtered CSV download. |
| `src/dashboard/pages/data_quality.py` | Render read-only quality checks, NCRB validation findings, and dataset comparisons. |
| `src/dashboard/pages/crime_analysis.py` | Render source-aware national trends, State/UT comparisons, crime-head visualizations, and descriptive observations. |
| `tests/test_dashboard_analytics.py` | Test catalogue, filters, quality calculations, NCRB calculations, and Streamlit page rendering. |

### Updated files

- `app.py` routes the three pages while preserving the Overview route.
- `src/dashboard/config.py` includes paths to the EDA tables and existing quality report.
- `tests/test_dashboard_analytics.py` includes an empty-input search regression test.

The shared services reuse existing project loaders and EDA helpers, including
`load_dataset`, `build_dataset_overview`, `summarize_numeric`,
`profile_data_quality`, the NCRB data service, and `validate_ncrb_tables`.
Streamlit data caching is used for discovery, loads, and quality summaries.

## Pages and calculations

### Dataset Explorer

- Discovers CSV files under `data/` and `reports/eda/tables/`, and categorizes
  them as Official NCRB, I4C, News coverage, or Supporting analytical datasets.
- Lists JSON, NPZ, and PDF artifacts separately; these are not treated as
  tabular data.
- Shows shape, source, schema, inferred data types, missing counts and
  percentages, unique counts, memory estimates, and date ranges for recognized
  date fields.
- Uses the existing EDA functions for numeric summaries and adds categorical
  frequency distributions.
- Supports global literal text search, dynamically generated column filters,
  numeric ranges, categorical selection/search, date ranges, pagination, visible
  column selection, and download of the filtered records as CSV.
- Filtering operates on a copy and preserves source values. Empty results show
  a clear message; searching an empty dataset safely returns an empty copy.

The memory figure is a Pandas in-memory estimate and is not the CSV file size.
Unique counts exclude missing values. Missing values are not silently replaced.

### Data Quality

- Defaults to the official NCRB State/UT dataset and provides selection of
  other discovered datasets.
- Reports rows, columns, missing cells and their percentage of all cells,
  exact duplicate rows, and duplicates as a percentage of rows.
- Reports duplicate rows participating in duplicate groups (`keep=False`) as
  well as rows beyond the first occurrence; records remain unchanged.
- Reuses existing checks for invalid non-empty dates, date/month mismatches,
  invalid month labels, categorical formatting, numerical IQR review flags,
  and archived EDA findings where applicable.
- Reuses `validate_ncrb_tables` to show published State/UT and crime-head
  reconciliation checks when the selected source is NCRB.
- Compares selected datasets independently using their own row/cell
  denominators. Checks that do not apply are represented as N/A, not zero.

Quality flags are review signals; they do not prove source observations are
incorrect. NCRB reconciliation checks arithmetic/transcription consistency,
not the underlying administrative reporting process. The page does not
automatically clean or correct flagged values.

### Crime Analysis

- Uses the existing NCRB State/UT and crime-head CSV sources and national
  trend/jurisdiction helpers.
- National metrics use the published **All India** total rows, and yearly
  changes use `(current year cases - previous year cases) / previous year cases
  × 100` when a prior year and non-zero denominator are available.
- State/UT comparisons include source rows typed `State` or `Union Territory`.
  Published State, UT, and All India subtotals are excluded to avoid counting
  aggregates as jurisdictions.
- Crime-head analysis includes only `record_type == "Crime head"` detail rows;
  section subtotals and the All India total are excluded.
- Year, State/UT, and crime-head controls are based on values available in the
  source tables. Charts and descriptive observations update from selected data.
- Uses interactive line, horizontal bar, heatmap, and treemap visualizations
  with source-aware labels and Plotly hover details.
- Reports incomplete crime-head detail coverage rather than filling missing
  source cells. A source dash remains missing, not zero.

NCRB counts are **official reported/registered cases**, not a measure of the
complete prevalence of cybercrime. These are counts, not crime rates. No
population-based rate is calculated by this page. Descriptive changes and
rankings do not establish causes.

## Data sources and safeguards

- **NCRB:** Registered cases by year, State/UT, and crime head, as published
  in the existing official tables. The analysis retains the source distinctions
  between detail rows and official totals.
- **I4C:** Included in the Explorer and Quality catalog as an independent
  dataset; its financial aggregates are not added to NCRB cases.
- **News:** News coverage files are separately categorized and inspected as
  article/media records, not as verified crime incidents or a proxy for
  registered cases.
- **EDA outputs:** Existing analytical CSV tables are discoverable as
  supporting datasets and existing quality profiles/reports are reused where
  available.

CSV path resolution is restricted to the project's `data/` and
`reports/eda/tables/` roots. Source files are only read. A missing, malformed,
or unavailable dataset produces an explicit error or empty state rather than
fabricated values.

## Validation

- **Complete project suite:** `python -m unittest discover -s tests -v` —
  **60 tests passed**.
- **Streamlit AppTest:** Existing Overview test and new page-routing tests
  successfully rendered the three analytical pages without Streamlit
  exceptions.
- **Compilation:** `python -m compileall -q app.py src tests` — passed.
- **Dashboard imports:** Dataset catalogue, quality and crime services, and all
  three page modules imported successfully.
- **Pylance:** Workspace diagnostics returned no issues after the empty-data
  fix.
- The test suite emitted non-failing Streamlit bare-mode/cache notices and
  Joblib/NumPy deprecation warnings from existing model artifact tests.

## Known limitations

- A dataset's source metadata and inferred category are only as complete as
  the files and project metadata currently available.
- Quality comparisons are descriptive and should not be read as a single
  cross-source quality score.
- The NCRB time series has a limited number of annual observations and should
  not be interpreted as a robust forecasting basis.
- Some NCRB crime-head/year values are unavailable in the source; filtered
  detail totals may therefore not reconcile for every year.
- The Advanced EDA, Machine Learning, and Insights & Reports dashboard pages
  remain outside this phase.
- Browser screenshot inspection was not performed; page behavior was checked
  with Streamlit AppTest.

## Run the dashboard

From the project root:

```powershell
python -m streamlit run app.py
```

Streamlit prints the local URL, typically `http://localhost:8501`.
