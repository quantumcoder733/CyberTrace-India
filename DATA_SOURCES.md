# CYBERTRACE INDIA — Data source and integration policy

CYBERTRACE INDIA uses separate datasets that describe different measurement systems. Do not join them into a synthetic row-level dataset or label their counts as interchangeable.

| Dataset | Unit of observation | What it measures | Intended use |
|---|---|---|---|
| `data/cybercrime-news-sample.csv` and its cleaned copy | News-article metadata record | Media coverage and associated extracted metadata | Describe article-volume trends, themes, tone, and attributed locations, with collection/coverage caveats |
| `data/official/ncrb_state_wise_2020_2024.csv` | State/UT-year registered-case count (plus explicit official totals) | NCRB cases registered under the release's cybercrime scope | Official administrative case-count and 2024 rate comparisons |
| `data/official/ncrb_crime_heads_2020_2024.csv` | Crime-head-year registered-case count (plus official subtotals) | NCRB classification of registered cases by crime head | Official crime-head composition and trend description |
| `data/official/i4c_financial_fraud_aggregates.csv` | Aggregate financial-fraud complaint / amount statement | NCRP and CFCFRMS measures with the period and qualifier stated by MHA/PIB | Contextual reporting on complaint burden and reported/saved/lien amounts; not an annual model series |

## Interpretation rules

1. A news article is not necessarily a cybercrime incident, police complaint, FIR, or victim report. Article count is a coverage measure.
2. NCRB “cases registered” are not NCRP complaints. Cases and complaints may use different thresholds, dates, classification rules, and administrative workflows.
3. I4C financial complaint totals and reported amounts are not NCRB crime-head counts. “Reported,” “marked as lien,” and “saved” are distinct measures; reported amounts are not treated as verified loss or recovery.
4. Compare datasets only in separate, clearly labeled analyses with compatible time periods, geography, denominators, and definitions. Do not make record-level matches without official linkage keys and a documented method.
5. Preserve source dashes as unavailable/missing. Preserve explicit numeric zero as zero. Never impute an unavailable value to zero.
6. Cite the source and its reporting period beside every chart/table. Keep the official source files and attribution in `data/official/SOURCE_METADATA.md`.

The official figures and their validation are documented in [`data/official/SOURCE_METADATA.md`](data/official/SOURCE_METADATA.md). This project has not trained a model or built a dashboard from these datasets.

## Exploratory analysis

The reproducible EDA pipeline is implemented in `src/eda/` and runs from the project root with:

```powershell
python -m src.eda.run_eda
```

It profiles each CSV in `data/` independently. Results are written to `reports/eda/` and new
figures to `figures/eda/`; the original source files and existing figures are not overwritten.
The generated report is `reports/eda/eda_report.md`, with column-level schema, missingness,
duplicate, date, and review-only outlier tables under `reports/eda/tables/`.

The primary-news analysis counts unique article IDs for tag frequencies and labels its time
series as media coverage. The primary table has no title/body field, so word counts are limited
to its supplied tags. News geography is treated as attached article metadata, not verified
incident/victim location. NCRB trends use registered cases; I4C statements retain their source
qualifier, units, and periods and are not annualized. Supporting aggregate, research, and patent
tables are summarized as separate sources and are not reconciled to the news sample.

## Machine-learning readiness

`src/features/ml_readiness.py` reviews the observed schemas and prepares only a conditional,
metadata-only prediction of the news source's coarse `tone` label. This is a weak-label exercise,
not sentiment analysis or a cybercrime outcome model: article text is absent and the tone label
has not been independently validated. Its sparse feature matrix and temporal split manifest are
written under `data/features/`; no estimator is trained. NCRB and I4C aggregates remain separate
and are not used as row-level model data. See `reports/ml_readiness_report.md` for feasibility,
leakage controls, evaluation recommendations, and required additional data.
