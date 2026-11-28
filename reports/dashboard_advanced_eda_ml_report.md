# CYBERTRACE INDIA — Advanced EDA and Machine Learning Dashboard

## Implementation

Added two dashboard modules while preserving the existing Overview, Dataset Explorer,
Data Quality, Crime Analysis, Financial Fraud, and News Coverage routes:

- **Advanced EDA** provides dataset selection, dynamic column selection, univariate and
  bivariate exploration, multivariate correlation and pairwise views, date-based
  aggregation, statistical summaries, cross-tabs, numeric pivots, and temporary
  transformation demonstrations.
- **Machine Learning** presents the saved tone experiment, model comparison, held-out
  evaluation, class-wise metrics, confusion matrix, saved coefficient rankings, saved
  held-out explanations, and metadata-only inference through the existing pipeline.

All data transformations are in-memory views. No cleaning, imputation, row deletion,
training, artifact regeneration, or test-prediction modification is performed.

## Data sources and provenance

### Advanced EDA

The page uses the existing safe CSV catalogue and loader. Users select one dataset at a
time from `data/` or `reports/eda/tables/`; source categories remain explicit. Existing
EDA tables and visualizations can also be browsed in the page. At inspection time, the
project contained 66 saved EDA tables and 35 saved EDA figures.

The selected source is not joined or combined with another source. NCRB tables describe
officially registered cases, I4C tables contain qualified portal aggregates, and news
tables describe article coverage and metadata only. Generic row-based summaries are
labelled as records, not crime incidents.

### Machine Learning

The page reads the saved feature manifest and model/evaluation artifacts:

- `data/features/news_tone_manifest.csv`
- `data/features/news_tone_feature_metadata.json`
- `reports/models/validation_model_comparison.csv`
- `reports/models/final_test_metrics.json`
- `reports/models/model_coefficients.csv`
- `reports/models/model_coefficient_rankings.csv`
- `reports/models/test_explanation_examples.csv`
- `models/trained/selected_tone_model_metadata.json`
- `models/trained/selected_tone_prediction_pipeline.joblib`

Inference calls `TonePredictionPipeline.load().predict(...)`. It does not call training or
artifact-preparation routines. Held-out examples and their local contributions are read
from the saved explanation file; article identifiers are not displayed.

## Analysis and metric definitions

### Advanced EDA

- Numeric summaries reuse the existing EDA implementation for count, mean, median, mode,
  variance, standard deviation, minimum, quartiles, maximum, IQR, skewness, and kurtosis.
- Category distributions count observed rows and retain original source labels.
- Potential outliers use Tukey's 1.5×IQR fences. A flagged value is a review candidate,
  not automatically an error.
- Correlation options are Pearson and Spearman. Neither establishes causation.
- Crosstabs display counts and row-normalized shares; numeric pivot tables support mean,
  sum, and median aggregations.
- Time-series views parse candidate date fields, allow inclusive date filtering, and
  aggregate by month or year. Invalid non-empty date strings are counted and excluded
  from that view only. Month-of-year comparisons appear only when multiple years are
  observed; no forecast is produced.
- Pairwise plots use deterministic bounded samples; category comparisons use the most
  frequent groups to keep charts usable.
- Binning and value replacement are temporary demonstrations. Missing values are not
  filled and duplicates are not removed.

### Saved ML experiment

- Target: `target_tone`, a source-supplied coarse tone label.
- Selected model: `LinearSVC(C=10, class_weight="balanced")`.
- Feature width: 815.
- Split strategy: chronological train through 2023, validation in 2024, and held-out test
  from 2025-01-01 through 2026-07-23. Manifest row counts are 11,165 train, 4,643
  validation, and 8,726 test.
- Selection: validation macro F1; the test partition was not used for model selection.
- Final saved test metrics: accuracy 0.777, balanced accuracy 0.413, macro F1 0.412, and
  weighted F1 0.784. The majority-class test accuracy is 0.831.
- Neutral-class test performance is weak: precision 0.005, recall 0.054, F1 0.010, and
  support 37.
- Prediction decision scores are uncalibrated LinearSVC margins, not probabilities.
  Coefficients and local feature contributions describe learned associations, not causes.

The target is not a verified sentiment label. Article title and body text are unavailable.
The experiment is not validated sentiment analysis, a fraud detector, or a predictor of
actual cybercrime incidents.

## Files created or modified

- `src/dashboard/eda_service.py` — reusable, read-only dynamic EDA calculations.
- `src/dashboard/ml_service.py` — cached loading and presentation of saved ML artifacts
  and inference.
- `src/dashboard/pages/advanced_eda.py` — Advanced EDA page.
- `src/dashboard/pages/machine_learning.py` — ML experiment page.
- `app.py` — routes the two completed pages and keeps Insights & Reports staged.
- `tests/test_dashboard_advanced_eda_ml.py` — service, prediction, empty-data, and
  Streamlit AppTest coverage.
- `reports/dashboard_advanced_eda_ml_report.md` — implementation and validation record.

No dependency manifest, source dataset, model artifact, or saved prediction file was
changed.

## Validation

- Complete project test suite: **79 tests passed**.
- Python compilation: **passed** with `python -m compileall -q src tests app.py`.
- Dashboard/service import check: **passed**.
- Workspace Pylance diagnostics: **no diagnostics**.
- Streamlit AppTest: Advanced EDA and Machine Learning pages rendered without exceptions;
  existing dashboard tests also passed.
- Saved pipeline smoke check: loaded `LinearSVC` from the saved artifact and produced a
  source-tone prediction with `decision_scores_are_probabilities=False`.

The test environment emitted non-fatal Streamlit bare-mode and Joblib/NumPy deprecation
warnings; they did not affect test or validation results.

## Known limitations

- EDA charts are bounded for readability and responsiveness: pairwise scatter samples
  at most 2,500 rows, pair plots at most 750 rows, KDE at most 20,000 rows, and group
  comparisons/crosstabs/pivots cap displayed categories.
- Date detection is intentionally based on date-like column names plus successful
  parsing; unusual date fields may not be offered automatically.
- IQR fences can flag legitimate extreme values and should not be used as automatic
  cleaning rules.
- Saved source-tone labels are imbalanced, particularly the neutral class, and test
  accuracy is below the majority-class baseline. Inference is limited to date and
  optional semicolon-separated metadata; it cannot inspect article text.
- Insights & Reports remains staged as requested.

## Launch

From the project root:

```powershell
streamlit run app.py
```
