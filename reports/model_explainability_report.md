# CYBERTRACE INDIA — Model Explainability and Prediction Validation

## Scope and reproducibility check

The selected `LinearSVC(C=10, class_weight='balanced')` was loaded from the saved model artifact; no classifier was retrained, no hyperparameters were tuned, and the final test set was not modified. The saved model reproduces the stored test predictions and all documented headline metrics from both the original feature matrix and the new raw-metadata prediction interface.

- Test records replayed: **8,726**.
- Maximum difference between rebuilt and saved Phase 06 feature matrices: **0**.
- Vocabulary fitting scope: **labeled training rows through 2023 only**.
- Rebuilt feature names and order match the saved LinearSVC coefficients.

## How the model and explanations work

LinearSVC learns a linear decision function for each source-tone class. A feature's coefficient is its learned weight in that class's score: positive weights raise that score when the feature is present, and negative weights lower it. For one prediction, the local feature contribution is `TF-IDF value × coefficient`; the class intercept also contributes to the decision score.

These weights and local contributions describe **model associations**, not causal effects, and not validated sentiment cues. Coefficient magnitude is a per-unit model weight, not a scale-adjusted global importance score; TF-IDF, calendar, and missingness features have different value ranges. The tag fields may reflect the upstream collection or annotation process. The model was trained to reproduce weak source-supplied tone labels.

LinearSVC's `decision_function` values are uncalibrated margins. They are **not probabilities**, should not be read as confidence percentages, and are not comparable across records as calibrated certainty.

### Strongest class coefficients

Top entries are selected by coefficient sign and magnitude, separately for each class.

| Class | Strongest positive coefficients | Strongest negative coefficients |
| --- | --- | --- |
| negative | `keywords::malware obfuscation` (+2.972), `keywords::vpn logging` (+2.677), `themes::cryptojacking techniques` (+2.632), `keywords::pact enforcement` (+2.585), `keywords::predictive banking apps` (+2.540) | `keywords::agreement ratification` (-3.262), `keywords::medical id protection` (-3.198), `keywords::encryption protocols` (-3.193), `themes::cloud storage access control and identity management` (-2.705), `keywords::virtual assistants banking` (-2.681) |
| neutral | `keywords::cybersecurity measures` (+6.192), `themes::hardware hacking & firmware exploits` (+6.001), `keywords::malware eradication` (+5.327), `themes::government emergency management systems` (+4.543), `themes::government human rights protections` (+4.367) | `keywords::threat intelligence gathering` (-4.547), `themes::government public safety protocols` (-4.421), `themes::network incident response strategies` (-4.341), `themes::government science and technology policy` (-4.282), `keywords::computer crime units` (-4.068) |
| positive | `keywords::agreement ratification` (+4.864), `keywords::encryption protocols` (+4.767), `keywords::medical id protection` (+3.978), `keywords::always-on vpn` (+3.658), `keywords::virtual assistants banking` (+3.385) | `keywords::consumer fraud education` (-3.619), `keywords::pact enforcement` (-3.612), `keywords::malware obfuscation` (-3.456), `themes::workforce reductions and layoff announcements` (-3.451), `keywords::vpn client software` (-3.440) |

The complete coefficient table and the top-ranked subset are saved as [model_coefficients.csv](models/model_coefficients.csv) and [model_coefficient_rankings.csv](models/model_coefficient_rankings.csv).

## Reusable prediction interface

The fitted vectorizers, their vocabulary and IDF weights, feature order, and training-only calendar scaling are stored with the selected estimator in [selected_tone_prediction_pipeline.joblib](../models/trained/selected_tone_prediction_pipeline.joblib). The preparation step re-created these transformers from labeled rows through 2023 and required their complete matrix to match the saved Phase 06 matrix before packaging them. It did not fit or update the classifier.

Required input: `date` (or `publication_date`). Optional inputs: semicolon-separated `themes`, `keywords`, and `matched_terms`; omitted or missing tags are safely treated as empty tag sets and get the existing missingness indicators. Target fields such as `tone` and `tone_label`, unsupported columns, and invalid dates are rejected.

```python
import pandas as pd
from src.models.prediction_pipeline import TonePredictionPipeline

pipeline = TonePredictionPipeline.load()
news = pd.read_csv('data/processed/cybercrime_cleaned.csv')
test_ids = pd.read_csv('data/features/news_tone_manifest.csv')
test_id = test_ids.loc[test_ids['split'].eq('test'), 'article_id'].iloc[0]
record = news.loc[news['article_id'].eq(test_id),
                  ['article_id', 'date', 'themes', 'keywords', 'matched_terms']]
result = pipeline.predict(record)[0]
print(result['predicted_source_tone'])
print(result['decision_scores'])  # raw margins, not probabilities
print(result['supporting_features'])
```

This demonstration selects an actual held-out test record and does not invent an article or prediction. No manually constructed TF-IDF vectors are needed.

## Test reliability and errors

| Actual class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| negative | 7,254 | 0.875 | 0.873 | 0.874 |
| neutral | 37 | 0.005 | 0.054 | 0.010 |
| positive | 1,435 | 0.403 | 0.312 | 0.352 |

Selected-model test accuracy is **0.777** versus **0.831** for the most-frequent baseline. Accuracy is misleading because negative labels are dominant: a classifier that predicts only negative already gets 83.1% accuracy, while its balanced accuracy is 0.333 and its macro F1 is 0.303.

The neutral test class has only 37 records. Its precision is 0.005, recall 0.054, and F1 0.010. These are highly uncertain and should not be generalized. The previously recorded approximate 95% Wilson interval for neutral recall is [0.015, 0.177].

Neutral-class coefficient rankings deserve extra caution: there were only 56 neutral training examples, and class-balanced weighting cannot create additional evidence or make the weak labels more reliable.

### Test error pairs

| Actual | Predicted | Test records |
| --- | --- | ---: |
| negative | positive | 652 |
| negative | neutral | 270 |
| neutral | negative | 22 |
| neutral | positive | 13 |
| positive | negative | 881 |
| positive | neutral | 106 |

The following examples are actual held-out test records. Only date and available tag metadata are shown; the dataset contains no article prose in this feature set. They are illustrative examples, not a representative sample of all errors.

| Article ID | Date | Actual | Predicted | Available theme/keyword metadata | Predicted-class decision score |
| --- | --- | --- | --- | --- | ---: |
| 68187f41661375d1a5a60984 | 2025-01-02 | negative | neutral | (no theme or keyword tag) | 0.196 |
| 69bc1cb5edbbccf9199e5ca4 | 2025-01-09 | negative | neutral | cybersecurity threats and solutions | 0.266 |
| 68430bd0210ca338ebb9ec7c | 2025-01-01 | negative | positive | (no theme or keyword tag) | -0.074 |
| 67b2f16168916ca487462eda | 2025-01-02 | negative | positive | (no theme or keyword tag) | -0.094 |
| 6842f2fbabe0f693251b0b3c | 2025-01-31 | neutral | negative | political scandals and controversies | -0.078 |
| 682e1b8499cad2df48752441 | 2025-02-02 | neutral | negative | (no theme or keyword tag) | 0.020 |
| 6a2eed9883fc01faba6716f8 | 2025-01-06 | neutral | positive | computer crime units | 0.168 |
| 68187e5c661375d1a55d95bb | 2025-01-22 | neutral | positive | (no theme or keyword tag) | -0.074 |
| 6a2a959e5cefb83fe81ad672 | 2025-01-02 | positive | negative | cybercrime laws and digital forensics | 0.826 |
| 69e8601e5cfa3e5ba5ef75ec | 2025-01-02 | positive | negative | network security policy development and enforcement | 0.613 |
| 68188181661375d1a5545c12 | 2025-01-07 | positive | neutral | (no theme or keyword tag) | -0.079 |
| 68430e09210ca338eb209fc4 | 2025-01-10 | positive | neutral | (no theme or keyword tag) | 0.154 |
| 415623b23a8c94d870138158 | 2025-01-01 | negative | negative | cybercrime laws and digital forensics; public safety technology and surveillance | 0.608 |
| 6931364c72115e88cff215b0 | 2025-11-27 | neutral | neutral | (no theme or keyword tag) | 0.176 |
| 6a2ac576c37f6c5e66f4ee50 | 2025-01-01 | positive | positive | (no theme or keyword tag) | -0.074 |

Selected example inputs and their local contributions are stored in [test_explanation_examples.csv](models/test_explanation_examples.csv) and [test_explanation_details.json](models/test_explanation_details.json).

## Visualizations

- [Largest positive and negative coefficients by class](../visualizations/models/model_coefficients_by_class.png)
- [Coefficient comparison across classes](../visualizations/models/coefficient_comparison.png)
- [Row-normalized final test confusion matrix](../visualizations/models/test_confusion_normalized.png)
- [Local explanations for selected real test records](../visualizations/models/test_prediction_explanations.png)

## Exact preprocessing and leakage safeguards

- TF-IDF uses separate phrase vocabularies for themes, keywords, and matched terms. The saved training vocabularies and IDF weights are applied as-is to new metadata; unseen tags do not add columns.
- Year scaling is fixed to training-period statistics. Month and weekday use the same cyclical sine/cosine representation as the original feature builder.
- Missing tag fields are represented by empty TF-IDF input plus the original missingness indicator. Missing dates are rejected because time features cannot be constructed.
- `tone`, `tone_label`, `target_tone`, and `priority` cannot be passed to the public prediction API. Identifiers are returned for alignment but never used as features.
- The pipeline was tested against the original chronological test predictions and metrics. The test records were only read for validation and explanation; no fitting or selection used them.

## Limitations

- The labels are source-provided weak labels with undocumented validation; this is not validated sentiment analysis.
- There are no article titles or bodies, so the model cannot interpret article language.
- Coefficients can be distributed across correlated tags; coefficient magnitude is not a unique or causal measure of importance.
- Decision margins are not calibrated probabilities. No confidence threshold should be applied as if they were probabilities.
- The neutral-class test support (37) is too small for dependable class-specific claims.
- Do not use this model as a cybercrime, victim, transaction, or financial-fraud detector.
