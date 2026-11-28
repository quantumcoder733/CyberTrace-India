# CYBERTRACE INDIA — Tone Model Training and Evaluation

## Objective and interpretation

This experiment predicts the dataset's **source-supplied coarse tone category** from article metadata. It is a weak-label reproduction exercise, not validated sentiment analysis, cybercrime prediction, or fraud detection. The article titles and bodies are not available, and the source's label-generation method is undocumented.

No original CSV was modified. The matrix and manifest preserve the Phase 06 chronological partitions. All estimators were fitted on training rows only; hyperparameters and the selected algorithm were chosen using 2024 validation metrics. The final test partition was evaluated only after selection.

## Partition integrity and class balance

| Partition | Rows | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: | ---: |
| train | 11,165 | 8,889 | 56 | 2,220 |
| validation | 4,643 | 3,718 | 26 | 899 |
| test | 8,726 | 7,254 | 37 | 1,435 |

- **Training dates:** 2019-01-01 to 2023-12-31; 11,165 rows.
- **Validation dates:** 2024-01-01 to 2024-12-31; 4,643 rows.
- **Test dates:** 2025-01-01 to 2026-07-23; 8,726 rows.
- All three classes occur in all partitions. However, the test set has only **37 neutral examples** (validation has 26, training has 56). This is too little for a precise or stable estimate of neutral-class performance; report it as exploratory.
- Selected model neutral recall on test: 0.054 (2/37); approximate 95% Wilson interval [0.015, 0.177].
- The source label is imbalanced. A most-frequent classifier predicts negative for every record, so raw accuracy alone is not an adequate selection metric.

## Leakage and feature checks

- The 815-column feature matrix contains phrase-level TF-IDF from `themes`, `keywords`, and `matched_terms`; missingness flags; standardized year; and cyclical month/weekday.
- Vocabulary, inverse-document-frequency weights, and year scaling were fit using training rows only. Validation and test rows were transformed with those learned settings.
- `tone` is the target and `tone_label` is an exact derived proxy; both are excluded from the feature matrix. `priority`, identifiers/URLs, date strings, geographic labels, organisations, and places are also excluded.
- The source matrix includes negative-valued calendar encodings. Logistic regression and LinearSVC use the full matrix. Multinomial Naive Bayes receives only non-negative tag-TF-IDF and tag-missingness columns because its multinomial likelihood requires non-negative inputs.
- No SMOTE or synthetic samples were used. Naive Bayes, which has no `class_weight` parameter, receives inverse-frequency sample weights computed from training labels only.

## Algorithms and validation selection

The most-frequent `DummyClassifier` establishes a no-skill baseline. Logistic regression and LinearSVC use `class_weight='balanced'`; their regularization values were compared on validation only. Multinomial Naive Bayes compares smoothing values with training-only inverse-frequency sample weights. No estimator sees validation or test labels while fitting.

Selection metric: **validation macro F1**, which weights negative, neutral, and positive equally. Exact ties are broken by balanced accuracy, then weighted F1. Accuracy is reported but is not used to select the model.

| Best validation configuration | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dummy_most_frequent | 0.801 | 0.333 | 0.267 | 0.333 | 0.296 | 0.712 |
| logistic_regression | 0.569 | 0.477 | 0.417 | 0.477 | 0.379 | 0.645 |
| linear_svc | 0.754 | 0.399 | 0.419 | 0.399 | 0.402 | 0.751 |
| multinomial_nb | 0.545 | 0.497 | 0.416 | 0.497 | 0.371 | 0.619 |

The full grid of validation-only results and per-class metrics is in [validation_model_comparison.csv](models/validation_model_comparison.csv); validation classification reports are in [validation_classification_reports.json](models/validation_classification_reports.json).

**Selected model:** linear svc, parameters `{'C': 10.0, 'class_weight': 'balanced'}`. Its validation macro F1 is 0.402, versus 0.296 for the most-frequent baseline. It exceeds the baseline on the chosen validation metric.

## Final test results

After validation selection was fixed, the selected model and fixed majority baseline were evaluated on the test partition. No test result was used to retune or change the selection.

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| selected linear_svc | 0.777 | 0.413 | 0.428 | 0.413 | 0.412 | 0.784 |
| dummy most frequent | 0.831 | 0.333 | 0.277 | 0.333 | 0.303 | 0.755 |

### Selected model: test metrics by class

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| negative | 7,254 | 0.875 | 0.873 | 0.874 |
| neutral | 37 | 0.005 | 0.054 | 0.010 |
| positive | 1,435 | 0.403 | 0.312 | 0.352 |

### Selected model: test confusion matrix

Rows are actual labels; columns are predicted labels. Neutral support is low, so even a small number of neutral errors materially changes recall.

| Actual \ Predicted | negative | neutral | positive |
| --- | ---: | ---: | ---: |
| negative | 6,332 | 270 | 652 |
| neutral | 22 | 2 | 13 |
| positive | 881 | 106 | 448 |

Full reports and confusion data: [final_test_metrics.json](models/final_test_metrics.json), [classification_reports.json](models/classification_reports.json), [selected confusion matrix](models/final_test_confusion_matrix.csv), [majority-baseline confusion matrix](models/baseline_test_confusion_matrix.csv), and [final test predictions](models/final_test_predictions.csv).

## Visualizations

- [Chronological class counts](../visualizations/models/class_distribution.png)
- [Validation model comparison](../visualizations/models/validation_model_comparison.png)
- [Validation per-class F1](../visualizations/models/validation_per_class_f1.png)
- [Validation one-vs-rest precision-recall curves](../visualizations/models/validation_precision_recall.png)
- [Selected-model test confusion heatmap](../visualizations/models/test_confusion_selected.png)
- [Majority-baseline test confusion heatmap](../visualizations/models/test_confusion_baseline.png)

## Saved artifacts and reproducibility

- Selected estimator: [`selected_tone_model.joblib`](../models/trained/selected_tone_model.joblib).
- Metadata and feature configuration: [selected_tone_model_metadata.json](../models/trained/selected_tone_model_metadata.json).
- Predictions can be replayed by rebuilding features with `src.features.feature_builder` and calling `src.models.prediction.predict_from_feature_dataset`. The saved bundle checks exact feature names and ordering before inference.
- Re-run from the project root with `python -m src.models.run_experiment`. This trains candidates on the fixed training partition, selects using validation, then evaluates the winner on test. Deterministic settings are used; no random split is performed.

## Limitations

- Tone categories are source-provided, not independently validated ground truth. Success means reproducing those labels from related metadata, not understanding article sentiment.
- There is no article prose, so text sentiment models cannot be evaluated.
- The 37 neutral test examples give a wide uncertainty interval. Neutral-class precision, recall, and F1 should not be generalized without more verified neutral examples.
- Metadata extraction and selection may be source-dependent; tag features can encode the upstream source's process rather than independent article meaning.
- Chronological holdout is preferable to random splitting, but it does not resolve source drift, selection bias, or unknown label definitions.
- Do not reinterpret this result as a cybercrime incidence, victim, financial-loss, or fraud-detection model. More data requirements are documented in [the readiness report](../ml_readiness_report.md).
