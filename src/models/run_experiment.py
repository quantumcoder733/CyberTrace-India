"""Run validation-only model selection and one final chronological test."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import load_npz

from src.features.feature_builder import FeatureDataset, PROJECT_ROOT
from src.features.feature_validation import (
    validate_feature_artifacts,
    validate_temporal_splits,
)
from src.models.evaluator import CLASS_ORDER
from src.models.prediction import predict_from_feature_dataset
from src.models.trainer import CandidateRun, TrainingStudy, run_training_study
from src.models.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_validation_model_comparison,
    plot_validation_per_class_f1,
    plot_validation_precision_recall,
)


DEFAULT_FEATURE_DIR = PROJECT_ROOT / "data" / "features"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "trained"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "models"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation_report.md"
DEFAULT_VISUALIZATION_DIR = PROJECT_ROOT / "visualizations" / "models"


def load_feature_artifacts(
    feature_dir: str | Path = DEFAULT_FEATURE_DIR,
) -> FeatureDataset:
    """Load and validate the matrix, target manifest, and feature configuration."""
    root = Path(feature_dir)
    matrix = load_npz(root / "news_tone_features.npz").tocsr()
    manifest = pd.read_csv(
        root / "news_tone_manifest.csv",
        dtype={"article_id": "string", "target_tone": "string", "split": "string"},
    )
    metadata = json.loads(
        (root / "news_tone_feature_metadata.json").read_text(encoding="utf-8")
    )
    feature_names = metadata["feature_names"]
    validate_feature_artifacts(matrix, manifest, feature_names)
    validate_temporal_splits(manifest)
    return FeatureDataset(matrix, manifest, feature_names, metadata)


def _best_runs(study: TrainingStudy) -> dict[str, CandidateRun]:
    return {"dummy_most_frequent": study.baseline, **study.best_by_algorithm}


def _metrics_row(name: str, metrics: dict[str, Any]) -> str:
    return (
        f"| {name} | {metrics['accuracy']:.3f} | "
        f"{metrics['balanced_accuracy']:.3f} | "
        f"{metrics['macro_precision']:.3f} | {metrics['macro_recall']:.3f} | "
        f"{metrics['macro_f1']:.3f} | {metrics['weighted_f1']:.3f} |"
    )


def _wilson_interval(successes: int, total: int, z_score: float = 1.96) -> tuple[float, float]:
    """Estimate uncertainty in minority-class recall with a Wilson interval."""
    if total <= 0:
        return (float("nan"), float("nan"))
    proportion = successes / total
    denominator = 1 + z_score**2 / total
    center = (proportion + z_score**2 / (2 * total)) / denominator
    radius = (
        z_score
        * np.sqrt(
            proportion * (1 - proportion) / total
            + z_score**2 / (4 * total**2)
        )
        / denominator
    )
    return (float(max(0.0, center - radius)), float(min(1.0, center + radius)))


def _write_evaluation_report(
    study: TrainingStudy,
    features: FeatureDataset,
    model_path: Path,
    report_path: Path,
) -> None:
    best_runs = _best_runs(study)
    validation_rows = [
        _metrics_row(name, candidate.validation_metrics)
        for name, candidate in best_runs.items()
    ]
    selected = study.selected
    neutral = study.selected_test_metrics["per_class"]["neutral"]
    neutral_true_positives = int(round(neutral["recall"] * neutral["support"]))
    neutral_ci = _wilson_interval(
        neutral_true_positives,
        neutral["support"],
    )
    split_table = []
    for split_name in ("train", "validation", "test"):
        subset = features.manifest.loc[features.manifest["split"].eq(split_name)]
        counts = subset["target_tone"].value_counts()
        split_table.append(
            f"| {split_name} | {len(subset):,} | "
            + " | ".join(f"{int(counts.get(label, 0)):,}" for label in CLASS_ORDER)
            + " |"
        )
    per_class_table = [
        "| Class | Support | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in CLASS_ORDER:
        values = study.selected_test_metrics["per_class"][label]
        per_class_table.append(
            f"| {label} | {values['support']:,} | {values['precision']:.3f} | "
            f"{values['recall']:.3f} | {values['f1']:.3f} |"
        )
    confusion_table = [
        "| Actual \\ Predicted | " + " | ".join(CLASS_ORDER) + " |",
        "| --- | " + " | ".join("---:" for _ in CLASS_ORDER) + " |",
    ]
    for label, row in zip(
        CLASS_ORDER,
        study.selected_test_metrics["confusion_matrix"],
    ):
        confusion_table.append(
            f"| {label} | " + " | ".join(f"{int(value):,}" for value in row) + " |"
        )

    split_dates = features.manifest.groupby("split")["publication_date"].agg(
        ["min", "max", "count"]
    )
    validation_macro = selected.validation_metrics["macro_f1"]
    baseline_validation_macro = study.baseline.validation_metrics["macro_f1"]
    model_label = selected.algorithm.replace("_", " ")
    report = [
        "# CYBERTRACE INDIA — Tone Model Training and Evaluation",
        "",
        "## Objective and interpretation",
        "",
        "This experiment predicts the dataset's **source-supplied coarse tone category** from "
        "article metadata. It is a weak-label reproduction exercise, not validated sentiment "
        "analysis, cybercrime prediction, or fraud detection. The article titles and bodies are "
        "not available, and the source's label-generation method is undocumented.",
        "",
        "No original CSV was modified. The matrix and manifest preserve the Phase 06 chronological "
        "partitions. All estimators were fitted on training rows only; hyperparameters and the "
        "selected algorithm were chosen using 2024 validation metrics. The final test partition "
        "was evaluated only after selection.",
        "",
        "## Partition integrity and class balance",
        "",
        "| Partition | Rows | Negative | Neutral | Positive |",
        "| --- | ---: | ---: | ---: | ---: |",
        *split_table,
        "",
        f"- **Training dates:** {split_dates.loc['train', 'min']} to "
        f"{split_dates.loc['train', 'max']}; {int(split_dates.loc['train', 'count']):,} rows.",
        f"- **Validation dates:** {split_dates.loc['validation', 'min']} to "
        f"{split_dates.loc['validation', 'max']}; "
        f"{int(split_dates.loc['validation', 'count']):,} rows.",
        f"- **Test dates:** {split_dates.loc['test', 'min']} to "
        f"{split_dates.loc['test', 'max']}; {int(split_dates.loc['test', 'count']):,} rows.",
        "- All three classes occur in all partitions. However, the test set has only **37 neutral "
        "examples** (validation has 26, training has 56). This is too little for a precise or "
        "stable estimate of neutral-class performance; report it as exploratory.",
        f"- Selected model neutral recall on test: {neutral['recall']:.3f} "
        f"({neutral_true_positives}/{neutral['support']}); approximate 95% Wilson interval "
        f"[{neutral_ci[0]:.3f}, {neutral_ci[1]:.3f}].",
        "- The source label is imbalanced. A most-frequent classifier predicts negative for every "
        "record, so raw accuracy alone is not an adequate selection metric.",
        "",
        "## Leakage and feature checks",
        "",
        "- The 815-column feature matrix contains phrase-level TF-IDF from `themes`, `keywords`, "
        "and `matched_terms`; missingness flags; standardized year; and cyclical month/weekday.",
        "- Vocabulary, inverse-document-frequency weights, and year scaling were fit using "
        "training rows only. Validation and test rows were transformed with those learned settings.",
        "- `tone` is the target and `tone_label` is an exact derived proxy; both are excluded from "
        "the feature matrix. `priority`, identifiers/URLs, date strings, geographic labels, "
        "organisations, and places are also excluded.",
        "- The source matrix includes negative-valued calendar encodings. Logistic regression and "
        "LinearSVC use the full matrix. Multinomial Naive Bayes receives only non-negative "
        "tag-TF-IDF and tag-missingness columns because its multinomial likelihood requires "
        "non-negative inputs.",
        "- No SMOTE or synthetic samples were used. Naive Bayes, which has no `class_weight` "
        "parameter, receives inverse-frequency sample weights computed from training labels only.",
        "",
        "## Algorithms and validation selection",
        "",
        "The most-frequent `DummyClassifier` establishes a no-skill baseline. Logistic regression "
        "and LinearSVC use `class_weight='balanced'`; their regularization values were compared "
        "on validation only. Multinomial Naive Bayes compares smoothing values with training-only "
        "inverse-frequency sample weights. No estimator sees validation or test labels while fitting.",
        "",
        "Selection metric: **validation macro F1**, which weights negative, neutral, and positive "
        "equally. Exact ties are broken by balanced accuracy, then weighted F1. Accuracy is "
        "reported but is not used to select the model.",
        "",
        "| Best validation configuration | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *validation_rows,
        "",
        "The full grid of validation-only results and per-class metrics is in "
        "[validation_model_comparison.csv](models/validation_model_comparison.csv); validation "
        "classification reports are in "
        "[validation_classification_reports.json](models/validation_classification_reports.json).",
        "",
        f"**Selected model:** {model_label}, parameters `{selected.parameters}`. Its validation "
        f"macro F1 is {validation_macro:.3f}, versus {baseline_validation_macro:.3f} for the "
        "most-frequent baseline. "
        + (
            "It exceeds the baseline on the chosen validation metric."
            if study.selected_beats_baseline_on_validation
            else "It does not exceed the baseline on the chosen validation metric; treat the "
            "learned model as unhelpful unless further evidence supports it."
        ),
        "",
        "## Final test results",
        "",
        "After validation selection was fixed, the selected model and fixed majority baseline were "
        "evaluated on the test partition. No test result was used to retune or change the selection.",
        "",
        "| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        _metrics_row("selected " + selected.algorithm, study.selected_test_metrics),
        _metrics_row("dummy most frequent", study.baseline_test_metrics),
        "",
        "### Selected model: test metrics by class",
        "",
        *per_class_table,
        "",
        "### Selected model: test confusion matrix",
        "",
        "Rows are actual labels; columns are predicted labels. Neutral support is low, so even "
        "a small number of neutral errors materially changes recall.",
        "",
        *confusion_table,
        "",
        "Full reports and confusion data: [final_test_metrics.json](models/final_test_metrics.json), "
        "[classification_reports.json](models/classification_reports.json), "
        "[selected confusion matrix](models/final_test_confusion_matrix.csv), "
        "[majority-baseline confusion matrix](models/baseline_test_confusion_matrix.csv), and "
        "[final test predictions](models/final_test_predictions.csv).",
        "",
        "## Visualizations",
        "",
        "- [Chronological class counts](../visualizations/models/class_distribution.png)",
        "- [Validation model comparison](../visualizations/models/validation_model_comparison.png)",
        "- [Validation per-class F1](../visualizations/models/validation_per_class_f1.png)",
        "- [Validation one-vs-rest precision-recall curves](../visualizations/models/validation_precision_recall.png)",
        "- [Selected-model test confusion heatmap](../visualizations/models/test_confusion_selected.png)",
        "- [Majority-baseline test confusion heatmap](../visualizations/models/test_confusion_baseline.png)",
        "",
        "## Saved artifacts and reproducibility",
        "",
        f"- Selected estimator: [`{model_path.name}`](../models/trained/{model_path.name}).",
        "- Metadata and feature configuration: "
        "[selected_tone_model_metadata.json](../models/trained/selected_tone_model_metadata.json).",
        "- Predictions can be replayed by rebuilding features with "
        "`src.features.feature_builder` and calling "
        "`src.models.prediction.predict_from_feature_dataset`. The saved bundle checks exact "
        "feature names and ordering before inference.",
        "- Re-run from the project root with `python -m src.models.run_experiment`. This trains "
        "candidates on the fixed training partition, selects using validation, then evaluates the "
        "winner on test. Deterministic settings are used; no random split is performed.",
        "",
        "## Limitations",
        "",
        "- Tone categories are source-provided, not independently validated ground truth. Success "
        "means reproducing those labels from related metadata, not understanding article sentiment.",
        "- There is no article prose, so text sentiment models cannot be evaluated.",
        "- The 37 neutral test examples give a wide uncertainty interval. Neutral-class precision, "
        "recall, and F1 should not be generalized without more verified neutral examples.",
        "- Metadata extraction and selection may be source-dependent; tag features can encode the "
        "upstream source's process rather than independent article meaning.",
        "- Chronological holdout is preferable to random splitting, but it does not resolve source "
        "drift, selection bias, or unknown label definitions.",
        "- Do not reinterpret this result as a cybercrime incidence, victim, financial-loss, or "
        "fraud-detection model. More data requirements are documented in "
        "[the readiness report](../ml_readiness_report.md).",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report), encoding="utf-8")


def run_experiment(
    feature_dir: str | Path = DEFAULT_FEATURE_DIR,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    visualization_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
) -> dict[str, Any]:
    """Run the full training/selection/test workflow and persist all evidence."""
    features = load_feature_artifacts(feature_dir)
    study = run_training_study(features)

    model_root = Path(model_dir)
    report_root = Path(report_dir)
    figure_root = Path(visualization_dir)
    model_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    model_path = model_root / "selected_tone_model.joblib"
    metadata_path = model_root / "selected_tone_model_metadata.json"
    comparison_path = report_root / "validation_model_comparison.csv"
    validation_reports_path = report_root / "validation_classification_reports.json"
    test_metrics_path = report_root / "final_test_metrics.json"
    classification_reports_path = report_root / "classification_reports.json"
    selected_confusion_path = report_root / "final_test_confusion_matrix.csv"
    baseline_confusion_path = report_root / "baseline_test_confusion_matrix.csv"
    predictions_path = report_root / "final_test_predictions.csv"

    comparison = study.comparison.copy()
    comparison["best_validation_configuration"] = False
    comparison["selected_for_test"] = False
    for candidate in study.best_by_algorithm.values():
        selector = comparison["algorithm"].eq(candidate.algorithm) & comparison[
            "parameters"
        ].eq(str(candidate.parameters))
        comparison.loc[selector, "best_validation_configuration"] = True
        if candidate is study.selected:
            comparison.loc[selector, "selected_for_test"] = True
    comparison.to_csv(comparison_path, index=False)

    best_runs = _best_runs(study)
    validation_reports = {
        name: {
            "parameters": candidate.parameters,
            "metrics": candidate.validation_metrics,
        }
        for name, candidate in best_runs.items()
    }
    validation_reports_path.write_text(
        json.dumps(validation_reports, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    final_metrics = {
        "selected_model": study.selected.algorithm,
        "selected_parameters": study.selected.parameters,
        "selection_metric": "validation macro F1",
        "test_partition_used_for_selection": False,
        "selected_model_test_metrics": study.selected_test_metrics,
        "majority_baseline_test_metrics": study.baseline_test_metrics,
    }
    test_metrics_path.write_text(
        json.dumps(final_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    classification_reports = {
        "selected_model_test": study.selected_test_metrics["classification_report"],
        "majority_baseline_test": study.baseline_test_metrics["classification_report"],
    }
    classification_reports_path.write_text(
        json.dumps(classification_reports, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    selected_confusion = pd.DataFrame(
        study.selected_test_metrics["confusion_matrix"],
        index=CLASS_ORDER,
        columns=CLASS_ORDER,
    )
    selected_confusion.index.name = "actual_tone"
    selected_confusion.to_csv(selected_confusion_path)
    baseline_confusion = pd.DataFrame(
        study.baseline_test_metrics["confusion_matrix"],
        index=CLASS_ORDER,
        columns=CLASS_ORDER,
    )
    baseline_confusion.index.name = "actual_tone"
    baseline_confusion.to_csv(baseline_confusion_path)

    test_mask = features.manifest["split"].eq("test").to_numpy()
    test_manifest = features.manifest.loc[test_mask].reset_index(drop=True)
    pd.DataFrame(
        {
            "article_id": test_manifest["article_id"],
            "publication_date": test_manifest["publication_date"],
            "actual_tone": study.test_actual,
            "predicted_tone": study.selected_test_predictions,
        }
    ).to_csv(predictions_path, index=False)

    bundle = {
        "estimator": study.selected.estimator,
        "model_name": study.selected.algorithm,
        "parameters": study.selected.parameters,
        "feature_names": features.feature_names,
        "feature_width": features.matrix.shape[1],
        "feature_configuration": {
            "tag_vectorizer": features.metadata["tag_vectorizer"],
            "tag_vocabulary_sizes": features.metadata["tag_vocabulary_sizes"],
            "calendar_scaling": features.metadata["calendar_scaling"],
        },
        "target_classes": list(CLASS_ORDER),
    }
    joblib.dump(bundle, model_path, compress=3)
    replayed_predictions = predict_from_feature_dataset(model_path, features)
    if not np.array_equal(
        replayed_predictions[test_mask],
        study.selected_test_predictions,
    ):
        raise RuntimeError("Serialized model did not reproduce selected test predictions.")
    if not np.array_equal(
        replayed_predictions,
        predict_from_feature_dataset(model_path, features),
    ):
        raise RuntimeError("Repeated serialized predictions were not deterministic.")

    best_summary = [
        {
            "algorithm": name,
            "parameters": candidate.parameters,
            **{
                metric: candidate.validation_metrics[metric]
                for metric in (
                    "accuracy",
                    "balanced_accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_f1",
                )
            },
        }
        for name, candidate in best_runs.items()
    ]
    summary = pd.DataFrame(best_summary).rename(
        columns={
            "accuracy": "validation_accuracy",
            "balanced_accuracy": "validation_balanced_accuracy",
            "macro_precision": "validation_macro_precision",
            "macro_recall": "validation_macro_recall",
            "macro_f1": "validation_macro_f1",
            "weighted_f1": "validation_weighted_f1",
        }
    )
    plot_class_distribution(
        features.manifest,
        figure_root / "class_distribution.png",
    )
    plot_validation_model_comparison(
        summary,
        figure_root / "validation_model_comparison.png",
    )
    plot_validation_per_class_f1(
        {name: candidate.validation_metrics for name, candidate in best_runs.items()},
        figure_root / "validation_per_class_f1.png",
    )
    plot_validation_precision_recall(
        features.manifest.loc[
            features.manifest["split"].eq("validation"), "target_tone"
        ].astype(str).to_numpy(),
        {
            name: candidate.validation_scores
            for name, candidate in best_runs.items()
        },
        figure_root / "validation_precision_recall.png",
    )
    plot_confusion_matrix(
        study.selected_test_metrics["confusion_matrix"],
        figure_root / "test_confusion_selected.png",
        title=f"Final test confusion matrix — {study.selected.algorithm}",
    )
    plot_confusion_matrix(
        study.baseline_test_metrics["confusion_matrix"],
        figure_root / "test_confusion_baseline.png",
        title="Final test confusion matrix — most-frequent baseline",
    )

    model_metadata = {
        "task": "weak-label source-tone metadata reproduction",
        "selected_algorithm": study.selected.algorithm,
        "selected_parameters": study.selected.parameters,
        "selection_metric": "validation macro F1; ties: balanced accuracy, weighted F1",
        "selected_validation_metrics": study.selected.validation_metrics,
        "baseline_validation_metrics": study.baseline.validation_metrics,
        "selected_test_metrics": study.selected_test_metrics,
        "baseline_test_metrics": study.baseline_test_metrics,
        "selected_beats_baseline_on_validation": (
            study.selected_beats_baseline_on_validation
        ),
        "feature_names": features.feature_names,
        "feature_width": features.matrix.shape[1],
        "training_partition_counts": features.metadata["split_counts"]["train"],
        "validation_partition_counts": features.metadata["split_counts"]["validation"],
        "test_partition_counts": features.metadata["split_counts"]["test"],
        "hyperparameter_grid": {
            "logistic_regression_C": [0.1, 1.0, 10.0],
            "linear_svc_C": [0.1, 1.0, 10.0],
            "multinomial_nb_alpha": [0.1, 1.0, 10.0],
        },
        "multinomial_nb_notes": (
            "Uses non-negative tag features and training-only inverse-frequency sample weights; "
            "calendar columns are omitted because some values are negative."
        ),
        "test_used_for_model_selection": False,
        "saved_model_reproduces_test_predictions": True,
        "sklearn_version": sklearn.__version__,
        "estimator_file": model_path.name,
    }
    metadata_path.write_text(
        json.dumps(model_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_file = Path(report_path)
    _write_evaluation_report(
        study,
        features,
        model_path,
        report_file,
    )
    return {
        "study": study,
        "model_path": model_path,
        "model_metadata_path": metadata_path,
        "report_path": report_file,
        "comparison_path": comparison_path,
        "figure_dir": figure_root,
        "test_predictions_path": predictions_path,
        "summary": summary,
    }


if __name__ == "__main__":
    result = run_experiment()
    study = result["study"]
    print("Selected:", study.selected.algorithm, study.selected.parameters)
    print("Validation macro F1:", study.selected.validation_metrics["macro_f1"])
    print("Final test metrics:", study.selected_test_metrics)
    print("Report:", result["report_path"])
