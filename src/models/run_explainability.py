"""Verify, explain, and document the saved LinearSVC without retraining it."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.feature_builder import DEFAULT_INPUT_PATH, PROJECT_ROOT
from src.models.evaluator import CLASS_ORDER, evaluate_predictions
from src.models.explainability import (
    build_coefficient_tables,
    confusion_pair_counts,
    select_actual_test_examples,
)
from src.models.explainability_visualization import (
    plot_class_coefficients,
    plot_coefficient_comparison,
    plot_normalized_confusion,
    plot_prediction_explanations,
)
from src.models.prediction import predict_from_feature_dataset
from src.models.prediction_pipeline import (
    DEFAULT_MODEL_PATH,
    DEFAULT_PIPELINE_PATH,
    TonePredictionPipeline,
    prepare_prediction_bundle,
)
from src.models.run_experiment import load_feature_artifacts


EVALUATION_METRICS_PATH = PROJECT_ROOT / "reports" / "models" / "final_test_metrics.json"
TEST_PREDICTIONS_PATH = (
    PROJECT_ROOT / "reports" / "models" / "final_test_predictions.csv"
)
EXPLAINABILITY_REPORT_PATH = PROJECT_ROOT / "reports" / "model_explainability_report.md"
EXPLAINABILITY_OUTPUT_DIR = PROJECT_ROOT / "reports" / "models"
EXPLAINABILITY_VISUALIZATION_DIR = PROJECT_ROOT / "visualizations" / "models"
TEST_METADATA_COLUMNS = (
    "article_id",
    "date",
    "themes",
    "keywords",
    "matched_terms",
)


def _safe_value(value: Any) -> Any:
    if value is None:
        return None
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _verify_test_reproduction(
    pipeline_path: Path,
    *,
    processed_data_path: Path,
    feature_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Recreate saved test predictions and metrics from both feature and raw paths."""
    features = load_feature_artifacts(feature_dir)
    bundle_prediction = predict_from_feature_dataset(
        pipeline_path,
        features,
    )
    test_mask = features.manifest["split"].eq("test").to_numpy()
    expected = pd.read_csv(
        TEST_PREDICTIONS_PATH,
        dtype={"article_id": "string"},
    )
    expected_ids = features.manifest.loc[test_mask, "article_id"].astype("string").reset_index(drop=True)
    if not expected["article_id"].astype("string").reset_index(drop=True).equals(expected_ids):
        raise ValueError("Saved test predictions no longer align with the fixed test manifest.")
    if not np.array_equal(
        bundle_prediction[test_mask],
        expected["predicted_tone"].astype(str).to_numpy(),
    ):
        raise ValueError("Loaded model does not reproduce the saved test predictions.")

    source = pd.read_csv(
        processed_data_path,
        dtype={"article_id": "string"},
        low_memory=False,
    )
    if source["article_id"].isna().any() or source["article_id"].duplicated().any():
        raise ValueError("Processed article IDs must be present and unique for alignment.")
    source_by_id = source.set_index("article_id")
    if not source_by_id.index.is_unique:
        raise ValueError("Processed article IDs must be unique for alignment.")
    if not expected_ids.isin(source_by_id.index).all():
        raise ValueError("The fixed test manifest contains IDs missing from source metadata.")
    raw_test = source_by_id.loc[
        expected_ids.tolist(),
        list(TEST_METADATA_COLUMNS[1:]),
    ].reset_index()
    raw_test = raw_test.loc[:, list(TEST_METADATA_COLUMNS)]
    pipeline = TonePredictionPipeline.load(pipeline_path)
    raw_results = pipeline.predict(raw_test, top_features=0)
    raw_predictions = np.asarray(
        [result["predicted_source_tone"] for result in raw_results],
        dtype=str,
    )
    if not np.array_equal(raw_predictions, expected["predicted_tone"].astype(str).to_numpy()):
        raise ValueError(
            "Raw-metadata inference does not reproduce the fixed test predictions."
        )

    actual = expected["actual_tone"].astype(str).to_numpy()
    if not np.array_equal(
        actual,
        features.manifest.loc[test_mask, "target_tone"].astype(str).to_numpy(),
    ):
        raise ValueError("Saved test labels differ from the fixed test manifest.")
    metrics = evaluate_predictions(actual, raw_predictions)
    documented = json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
    expected_metrics = documented["selected_model_test_metrics"]
    for metric in (
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ):
        if not math.isclose(
            metrics[metric],
            expected_metrics[metric],
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError(f"Recomputed {metric} differs from the saved evaluation.")
    if metrics["confusion_matrix"] != expected_metrics["confusion_matrix"]:
        raise ValueError("Recomputed confusion matrix differs from the saved evaluation.")

    test_frame = raw_test.copy()
    test_frame["actual_tone"] = actual
    test_frame["predicted_tone"] = raw_predictions
    for label in CLASS_ORDER:
        test_frame[f"decision_score_{label}"] = [
            result["decision_scores"][label] for result in raw_results
        ]
    return metrics, test_frame, raw_results


def _format_top_features(
    rankings: pd.DataFrame,
    class_label: str,
    direction: str,
    count: int = 5,
) -> str:
    subset = rankings.loc[
        rankings["class"].eq(class_label)
        & rankings["direction"].eq(direction)
    ].head(count)
    return ", ".join(
        f"`{row.feature}` ({row.coefficient:+.3f})"
        for row in subset.itertuples(index=False)
    ) or "No features in this direction."


def _write_report(
    *,
    metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    rankings: pd.DataFrame,
    error_counts: pd.DataFrame,
    examples: pd.DataFrame,
    example_explanations: list[dict[str, Any]],
    preprocessing: dict[str, Any],
    test_row_count: int,
    report_path: Path,
) -> None:
    class_rows = []
    for label in CLASS_ORDER:
        values = metrics["per_class"][label]
        class_rows.append(
            f"| {label} | {values['support']:,} | {values['precision']:.3f} | "
            f"{values['recall']:.3f} | {values['f1']:.3f} |"
        )
    error_rows = [
        f"| {row.actual} | {row.predicted} | {int(row.records):,} |"
        for row in error_counts.itertuples(index=False)
        if row.actual != row.predicted
    ]
    coefficient_rows = []
    for label in CLASS_ORDER:
        coefficient_rows.append(
            f"| {label} | {_format_top_features(rankings, label, 'positive')} | "
            f"{_format_top_features(rankings, label, 'negative')} |"
        )
    example_rows = []
    for index, (_, row) in enumerate(examples.iterrows()):
        explanation = example_explanations[index]
        theme = str(_safe_value(row.get("themes")) or "")
        keyword = str(_safe_value(row.get("keywords")) or "")
        metadata_text = theme or keyword or "(no theme or keyword tag)"
        metadata_text = metadata_text.replace("|", "\\|").replace("\n", " ")[:100]
        example_rows.append(
            f"| {row['article_id']} | {row['date']} | {row['actual_tone']} | "
            f"{row['predicted_tone']} | {metadata_text} | "
            f"{explanation['decision_scores'][explanation['predicted_source_tone']]:.3f} |"
        )

    selected_test_accuracy = metrics["accuracy"]
    baseline_test_accuracy = baseline_metrics["accuracy"]
    report = [
        "# CYBERTRACE INDIA — Model Explainability and Prediction Validation",
        "",
        "## Scope and reproducibility check",
        "",
        "The selected `LinearSVC(C=10, class_weight='balanced')` was loaded from the saved model "
        "artifact; no classifier was retrained, no hyperparameters were tuned, and the final test "
        "set was not modified. The saved model reproduces the stored test predictions and all "
        "documented headline metrics from both the original feature matrix and the new raw-metadata "
        "prediction interface.",
        "",
        f"- Test records replayed: **{test_row_count:,}**.",
        f"- Maximum difference between rebuilt and saved Phase 06 feature matrices: "
        f"**{preprocessing['maximum_matrix_difference']:.3g}**.",
        f"- Vocabulary fitting scope: **{preprocessing['fit_scope']}**.",
        "- Rebuilt feature names and order match the saved LinearSVC coefficients.",
        "",
        "## How the model and explanations work",
        "",
        "LinearSVC learns a linear decision function for each source-tone class. A feature's "
        "coefficient is its learned weight in that class's score: positive weights raise that "
        "score when the feature is present, and negative weights lower it. For one prediction, "
        "the local feature contribution is `TF-IDF value × coefficient`; the class intercept "
        "also contributes to the decision score.",
        "",
        "These weights and local contributions describe **model associations**, not causal effects, "
        "and not validated sentiment cues. Coefficient magnitude is a per-unit model weight, not a "
        "scale-adjusted global importance score; TF-IDF, calendar, and missingness features have "
        "different value ranges. The tag fields may reflect the upstream collection or annotation "
        "process. The model was trained to reproduce weak source-supplied tone labels.",
        "",
        "LinearSVC's `decision_function` values are uncalibrated margins. They are **not "
        "probabilities**, should not be read as confidence percentages, and are not comparable "
        "across records as calibrated certainty.",
        "",
        "### Strongest class coefficients",
        "",
        "Top entries are selected by coefficient sign and magnitude, separately for each class.",
        "",
        "| Class | Strongest positive coefficients | Strongest negative coefficients |",
        "| --- | --- | --- |",
        *coefficient_rows,
        "",
        "The complete coefficient table and the top-ranked subset are saved as "
        "[model_coefficients.csv](models/model_coefficients.csv) and "
        "[model_coefficient_rankings.csv](models/model_coefficient_rankings.csv).",
        "",
        "## Reusable prediction interface",
        "",
        "The fitted vectorizers, their vocabulary and IDF weights, feature order, and training-only "
        "calendar scaling are stored with the selected estimator in "
        "[selected_tone_prediction_pipeline.joblib](../models/trained/selected_tone_prediction_pipeline.joblib). "
        "The preparation step re-created these transformers from labeled rows through 2023 and "
        "required their complete matrix to match the saved Phase 06 matrix before packaging them. "
        "It did not fit or update the classifier.",
        "",
        "Required input: `date` (or `publication_date`). Optional inputs: semicolon-separated "
        "`themes`, `keywords`, and `matched_terms`; omitted or missing tags are safely treated as "
        "empty tag sets and get the existing missingness indicators. Target fields such as `tone` "
        "and `tone_label`, unsupported columns, and invalid dates are rejected.",
        "",
        "```python",
        "import pandas as pd",
        "from src.models.prediction_pipeline import TonePredictionPipeline",
        "",
        "pipeline = TonePredictionPipeline.load()",
        "news = pd.read_csv('data/processed/cybercrime_cleaned.csv')",
        "test_ids = pd.read_csv('data/features/news_tone_manifest.csv')",
        "test_id = test_ids.loc[test_ids['split'].eq('test'), 'article_id'].iloc[0]",
        "record = news.loc[news['article_id'].eq(test_id),",
        "                  ['article_id', 'date', 'themes', 'keywords', 'matched_terms']]",
        "result = pipeline.predict(record)[0]",
        "print(result['predicted_source_tone'])",
        "print(result['decision_scores'])  # raw margins, not probabilities",
        "print(result['supporting_features'])",
        "```",
        "",
        "This demonstration selects an actual held-out test record and does not invent an article "
        "or prediction. No manually constructed TF-IDF vectors are needed.",
        "",
        "## Test reliability and errors",
        "",
        "| Actual class | Support | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
        *class_rows,
        "",
        f"Selected-model test accuracy is **{selected_test_accuracy:.3f}** versus "
        f"**{baseline_test_accuracy:.3f}** for the most-frequent baseline. Accuracy is misleading "
        "because negative labels are dominant: a classifier that predicts only negative already "
        f"gets {baseline_test_accuracy:.1%} accuracy, while its balanced accuracy is "
        f"{baseline_metrics['balanced_accuracy']:.3f} and its macro F1 is "
        f"{baseline_metrics['macro_f1']:.3f}.",
        "",
        "The neutral test class has only 37 records. Its precision is "
        f"{metrics['per_class']['neutral']['precision']:.3f}, recall "
        f"{metrics['per_class']['neutral']['recall']:.3f}, and F1 "
        f"{metrics['per_class']['neutral']['f1']:.3f}. These are highly uncertain and should not "
        "be generalized. The previously recorded approximate 95% Wilson interval for neutral "
        "recall is [0.015, 0.177].",
        "",
        "Neutral-class coefficient rankings deserve extra caution: there were only 56 neutral "
        "training examples, and class-balanced weighting cannot create additional evidence or "
        "make the weak labels more reliable.",
        "",
        "### Test error pairs",
        "",
        "| Actual | Predicted | Test records |",
        "| --- | --- | ---: |",
        *error_rows,
        "",
        "The following examples are actual held-out test records. Only date and available tag "
        "metadata are shown; the dataset contains no article prose in this feature set. They are "
        "illustrative examples, not a representative sample of all errors.",
        "",
        "| Article ID | Date | Actual | Predicted | Available theme/keyword metadata | Predicted-class decision score |",
        "| --- | --- | --- | --- | --- | ---: |",
        *example_rows,
        "",
        "Selected example inputs and their local contributions are stored in "
        "[test_explanation_examples.csv](models/test_explanation_examples.csv) and "
        "[test_explanation_details.json](models/test_explanation_details.json).",
        "",
        "## Visualizations",
        "",
        "- [Largest positive and negative coefficients by class](../visualizations/models/model_coefficients_by_class.png)",
        "- [Coefficient comparison across classes](../visualizations/models/coefficient_comparison.png)",
        "- [Row-normalized final test confusion matrix](../visualizations/models/test_confusion_normalized.png)",
        "- [Local explanations for selected real test records](../visualizations/models/test_prediction_explanations.png)",
        "",
        "## Exact preprocessing and leakage safeguards",
        "",
        "- TF-IDF uses separate phrase vocabularies for themes, keywords, and matched terms. The "
        "saved training vocabularies and IDF weights are applied as-is to new metadata; unseen "
        "tags do not add columns.",
        "- Year scaling is fixed to training-period statistics. Month and weekday use the same "
        "cyclical sine/cosine representation as the original feature builder.",
        "- Missing tag fields are represented by empty TF-IDF input plus the original missingness "
        "indicator. Missing dates are rejected because time features cannot be constructed.",
        "- `tone`, `tone_label`, `target_tone`, and `priority` cannot be passed to the public "
        "prediction API. Identifiers are returned for alignment but never used as features.",
        "- The pipeline was tested against the original chronological test predictions and metrics. "
        "The test records were only read for validation and explanation; no fitting or selection "
        "used them.",
        "",
        "## Limitations",
        "",
        "- The labels are source-provided weak labels with undocumented validation; this is not "
        "validated sentiment analysis.",
        "- There are no article titles or bodies, so the model cannot interpret article language.",
        "- Coefficients can be distributed across correlated tags; coefficient magnitude is not "
        "a unique or causal measure of importance.",
        "- Decision margins are not calibrated probabilities. No confidence threshold should be "
        "applied as if they were probabilities.",
        "- The neutral-class test support (37) is too small for dependable class-specific claims.",
        "- Do not use this model as a cybercrime, victim, transaction, or financial-fraud detector.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report), encoding="utf-8")


def run_explainability(
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    pipeline_path: str | Path = DEFAULT_PIPELINE_PATH,
    processed_data_path: str | Path = DEFAULT_INPUT_PATH,
    feature_dir: str | Path = PROJECT_ROOT / "data" / "features",
    output_dir: str | Path = EXPLAINABILITY_OUTPUT_DIR,
    visualization_dir: str | Path = EXPLAINABILITY_VISUALIZATION_DIR,
    report_path: str | Path = EXPLAINABILITY_REPORT_PATH,
) -> dict[str, Any]:
    """Prepare a verified inference bundle and persist explanations/evidence."""
    preparation = prepare_prediction_bundle(
        model_path=model_path,
        output_path=pipeline_path,
        processed_data_path=processed_data_path,
        feature_dir=feature_dir,
    )
    pipeline = TonePredictionPipeline.load(pipeline_path)
    metrics, test_frame, _ = _verify_test_reproduction(
        Path(pipeline_path),
        processed_data_path=Path(processed_data_path),
        feature_dir=Path(feature_dir),
    )
    all_coefficients, rankings = build_coefficient_tables(
        pipeline.estimator,
        pipeline.feature_names,
        top_n=20,
    )
    error_counts = confusion_pair_counts(
        test_frame["actual_tone"].to_numpy(dtype=str),
        test_frame["predicted_tone"].to_numpy(dtype=str),
    )
    examples = select_actual_test_examples(test_frame, max_per_error_pair=2)
    example_inputs = examples.loc[:, list(TEST_METADATA_COLUMNS)]
    example_explanations = pipeline.predict(example_inputs, top_features=5)

    output_root = Path(output_dir)
    figure_root = Path(visualization_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    coefficient_path = output_root / "model_coefficients.csv"
    ranking_path = output_root / "model_coefficient_rankings.csv"
    error_counts_path = output_root / "test_error_pair_counts.csv"
    examples_path = output_root / "test_explanation_examples.csv"
    details_path = output_root / "test_explanation_details.json"
    coefficient_path_all = all_coefficients.sort_values(
        ["class", "absolute_coefficient"],
        ascending=[True, False],
    )
    coefficient_path_all.to_csv(coefficient_path, index=False)
    rankings.to_csv(ranking_path, index=False)
    error_counts.to_csv(error_counts_path, index=False)

    examples_output = examples.loc[
        :,
        [
            "article_id",
            "date",
            "actual_tone",
            "predicted_tone",
            "themes",
            "keywords",
            "matched_terms",
        ],
    ].copy()
    for label in CLASS_ORDER:
        examples_output[f"decision_score_{label}"] = [
            result["decision_scores"][label] for result in example_explanations
        ]
    examples_output["supporting_features"] = [
        json.dumps(result["supporting_features"], ensure_ascii=False)
        for result in example_explanations
    ]
    examples_output["opposing_features"] = [
        json.dumps(result["opposing_features"], ensure_ascii=False)
        for result in example_explanations
    ]
    examples_output.to_csv(examples_path, index=False)
    details = [
        {
            "actual_tone": str(row["actual_tone"]),
            "date": str(row["date"]),
            "metadata": {
                column: _safe_value(row[column])
                for column in TEST_METADATA_COLUMNS
                if column != "date"
            },
            "explanation": explanation,
        }
        for (_, row), explanation in zip(examples.iterrows(), example_explanations)
    ]
    details_path.write_text(
        json.dumps(details, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    plot_class_coefficients(
        rankings,
        figure_root / "model_coefficients_by_class.png",
    )
    plot_coefficient_comparison(
        all_coefficients,
        figure_root / "coefficient_comparison.png",
    )
    documented = json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
    plot_normalized_confusion(
        documented["selected_model_test_metrics"]["confusion_matrix"],
        figure_root / "test_confusion_normalized.png",
    )
    plot_prediction_explanations(
        examples,
        example_explanations,
        figure_root / "test_prediction_explanations.png",
    )

    pipeline_metadata = {
        "selected_algorithm": pipeline.estimator.__class__.__name__,
        "selected_parameters": pipeline.estimator.get_params(deep=False),
        "feature_count": len(pipeline.feature_names),
        "classes": list(CLASS_ORDER),
        "fit_scope": preparation["fit_scope"],
        "verified_against_phase_06_matrix": True,
        "maximum_matrix_difference": preparation["maximum_matrix_difference"],
        "raw_test_predictions_reproduced": True,
        "documented_test_metrics_reproduced": True,
        "decision_scores_are_probabilities": False,
    }
    metadata_path = Path(pipeline_path).with_name(
        "selected_tone_prediction_pipeline_metadata.json"
    )
    metadata_path.write_text(
        json.dumps(pipeline_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_report(
        metrics=metrics,
        baseline_metrics=documented["majority_baseline_test_metrics"],
        rankings=rankings,
        error_counts=error_counts,
        examples=examples,
        example_explanations=example_explanations,
        preprocessing=preparation,
        test_row_count=len(test_frame),
        report_path=Path(report_path),
    )
    return {
        "pipeline_path": Path(pipeline_path),
        "metadata_path": metadata_path,
        "report_path": Path(report_path),
        "coefficient_path": coefficient_path,
        "ranking_path": ranking_path,
        "error_counts_path": error_counts_path,
        "examples_path": examples_path,
        "visualization_dir": figure_root,
        "metrics": metrics,
        "test_rows": len(test_frame),
        "example_rows": len(examples),
    }


if __name__ == "__main__":
    result = run_explainability()
    print("Prediction pipeline:", result["pipeline_path"])
    print("Test rows reproduced:", result["test_rows"])
    print("Explainability report:", result["report_path"])
