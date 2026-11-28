# CYBERTRACE INDIA — Insights & Reports Dashboard

## Implementation summary

Implemented the final **Insights & Reports** page as a source-aware executive briefing and download center. The page reuses the existing dashboard services, EDA tables, validation checks, and saved ML reports; it does not retrain the model, update artifacts, rewrite reports, or modify any dataset.

The page provides:

- An executive summary with separately labelled NCRB, I4C, news, and ML metrics.
- Dynamic findings for official registered-case trends, jurisdiction counts, crime heads, I4C qualified statements, article coverage, data quality, saved EDA associations, and the saved ML experiment.
- Interactive Plotly charts with downloadable HTML exports.
- Existing EDA and ML PNG downloads, separately categorized; legacy root-level figures are identified as legacy and are not used to substantiate calculated findings.
- A report inventory and read-only download buttons for project reports, with unavailable files explicitly marked.
- A concise methodology, source definitions, and prominent interpretation limitations.

The new calculations use the existing `data_service`, `crime_service`, `financial_service`, `news_service`, `quality_service`, and `ml_service` APIs. Saved EDA evidence is loaded only from an explicit allow-list of CSV tables.

## Sources and definitions

### Official NCRB

Source files: `data/official/ncrb_state_wise_2020_2024.csv` and `data/official/ncrb_crime_heads_2020_2024.csv`.

- NCRB observations are **registered cybercrime cases** for the source-defined scope, not all incidents, complaints, or financial transactions.
- Totals and State/UT jurisdiction rows are kept distinct. Official subtotal rows are excluded from State/UT rankings.
- YoY change is `(current published All India cases / previous published All India cases - 1) × 100`.
- State comparisons use the selected report-year raw count and are not presented as crime-rate or risk rankings.
- Crime-head findings use detail rows only. The latest detail breakdown is explicitly checked against the published All India total; unavailable source cells are not replaced with zero.
- 2024 evidence currently shows 101,928 All India registered cases, a 17.945% increase over 2023. Telangana has the highest 2024 State/UT raw count (27,230). Computer Related Offences is the largest detail head (36,920; 36.22% of the 2024 total).

### I4C / NCRP / CFCFRMS

Source file: `data/official/i4c_financial_fraud_aggregates.csv`.

The page preserves each measure's qualifier, unit, source system, and period/as-of date. It does not annualize, combine, or convert the statements into observations:

- 2021–2025: **more than** 6,589,201 financial-fraud complaints, **more than** ₹55,050 crore reported, **more than** ₹8,189 crore marked as lien, and **more than** 195,760 FIRs registered.
- As of 30 June 2026: **more than** 32.80 lakh complaints covered by the saved-amount statement and **more than** ₹11,158 crore reported saved.

Complaint, FIR, reported amount, lien amount, and saved amount are distinct. A lien is not described as recovered money. These I4C figures are not combined with NCRB registered-case statistics.

### News coverage

Primary source: `data/processed/cybercrime_cleaned.csv`. Supporting geography aggregates are loaded and shown separately from the article sample.

- Counts refer to unique article records or article-tag mentions, not cybercrime incidents.
- The current primary sample contains 24,600 article records dated from 2019-01-01 to 2026-07-23.
- Current top tags are “cybercrime laws and digital forensics” (6,808 article mentions) and “sim” (700 organisation mentions).
- The 2026 series is marked as a partial calendar year; full-year comparisons are not implied.
- Geography fields are article metadata labels. No victim, offender, incident, or police-jurisdiction location is inferred.
- Tone categories are source-supplied labels. Article title/body text is unavailable, so no claim of text-based sentiment analysis is made.

### EDA and quality

The page calculates live article-quality indicators using the existing quality profiler and reads saved missingness, outlier, summary, and association tables.

- The processed article table has 24,600 rows, 24 columns, 80.99% cell completeness, no exact duplicate rows, no invalid non-empty dates, and no date/month mismatches in the saved EDA quality profile.
- The saved priority summary reports mean 7.373, median 8, and 404 observations outside the 1.5×IQR review fences. The priority scale is undocumented; these are review flags, not invalid-value determinations.
- The saved priority/year Spearman correlation is approximately 0.0065. It is descriptive, not causal.
- The 2024 NCRB State/UT association table is shown only as descriptive association evidence.
- The supporting `monthly.csv` aggregate and primary article monthly series are compared as separate sources. The current artifacts show 0 exact monthly count matches across 91 compared months (97,895 supporting aggregate counts versus 24,600 article records). This mismatch is not reconciled or treated as a shared population.
- Missing values and quality findings are displayed without imputation or record deletion.

### Machine learning

Sources: saved files under `reports/models/`, `models/trained/`, and `data/features/`.

- Objective: reproduce the source-supplied coarse tone label using article metadata, not article prose.
- Selected saved model: LinearSVC; 815 features; selection metric: validation macro F1.
- Frozen chronological partitions: 11,165 training rows, 4,643 validation rows, and 8,726 test rows.
- Test accuracy is 0.777 versus 0.831 for the majority-class baseline; balanced accuracy is 0.413, macro F1 is 0.412, and weighted F1 is 0.784.
- Neutral test performance is weak: precision 0.005, recall 0.054, F1 0.010, support 37.
- Coefficient rankings are shown as learned feature associations, not causal explanations. The test set remains unchanged and is not used for model selection.

The experiment is not a fraud detector, validated sentiment analysis model, or predictor of actual cybercrime incidents.

## Visualizations and downloads

- **NCRB:** national trend, State/UT comparison, and crime-head distribution charts.
- **I4C:** complaint/FIR statement values, reported/lien amounts, and a separate saved-amount chart; no unsupported time series is created.
- **News:** yearly/monthly article coverage, top reported themes, source-supplied tone, and separate supporting geography tables.
- **EDA:** live article quality, missingness, priority statistics, saved outlier flags, and saved associations.
- **Machine learning:** saved validation comparison, test metrics, class-wise performance, and coefficient rankings.
- Interactive page charts are downloadable as HTML. Existing PNGs are made available directly by source group. Static Plotly PNG rendering is not promised when its optional renderer is unavailable.
- Validation found 54 existing PNG visualizations and no installed Kaleido renderer. Therefore the page provides direct downloads for those PNGs and HTML exports for the newly rendered charts, but does not offer a generated PNG export.
- Reports include source notes, the dataset audit, EDA and quality reports, ML reports, and prior dashboard implementation reports. Availability is checked at render time; missing files are identified rather than synthesized.
- Original root-level legacy figures are downloadable under a separate label and are not used as evidence in the dynamically calculated findings.

## Methodology and limitations

The methodology section documents acquisition, auditing, non-destructive cleaning, validation, EDA, feature engineering, model selection, test evaluation, and dashboard development, with pointers to the existing implementation and reports.

Key boundaries presented in the UI:

1. NCRB registered cases are not all cybercrime incidence.
2. I4C statements are qualified portal and financial-fraud aggregates, separate from NCRB counts.
3. News article coverage is not crime incidence; geography labels are not verified incident locations.
4. Article text is unavailable and tone is source-supplied.
5. Neutral-class model performance is weak, and the model is not a fraud detector.
6. Supporting aggregate datasets may have different populations and counting units.
7. Correlation does not establish causation; raw jurisdiction counts are not crime rates.
8. No source dataset or saved model artifact is modified by this page.

## Files created or modified

- `src/dashboard/insights_service.py` — source-separated insight calculations, report/chart discovery, safe asset reads, and HTML export.
- `src/dashboard/pages/insights_reports.py` — final executive page, methodology, source limitations, and download center.
- `app.py` — routes the existing navigation item to the new page.
- `tests/test_dashboard_insights_reports.py` — focused calculations, source separation, missing files, downloads, exports, methodology, and page rendering tests.
- `reports/dashboard_insights_reports_report.md` — this implementation report.

## Tests and validation

Validation completed:

- Full project suite: **91 tests passed**.
- Python compilation: **75 Python files compiled** without writing bytecode.
- Dashboard import check: passed.
- Pylance workspace diagnostics: **no diagnostics**.
- Streamlit AppTest: Insights & Reports rendered without exceptions as part of the full suite.
- Report inventory: **13 of 13** requested/project implementation reports available.
- Chart export check: HTML export available; 54 existing PNGs discoverable; Kaleido static renderer unavailable.
