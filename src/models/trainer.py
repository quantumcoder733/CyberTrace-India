"""Train candidate sparse classifiers on train rows and select on validation."""

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.features.feature_builder import FeatureDataset
from src.features.feature_validation import (
    validate_feature_artifacts,
    validate_temporal_splits,
)
from src.models.baseline import fit_most_frequent_baseline
from src.models.evaluator import CLASS_ORDER, evaluate_predictions
from src.models.model_comparison import (
    best_candidate_per_algorithm,
    select_best_trained_model,
)


@dataclass
class CandidateRun:
    """One fitted candidate, evaluated only on the validation partition."""

    algorithm: str
    parameters: dict[str, Any]
    estimator: Any
    validation_metrics: dict[str, Any]
    validation_predictions: np.ndarray
    validation_scores: np.ndarray


@dataclass
class TrainingStudy:
    """Validation-selected model and final held-out evaluation results."""

    candidates: list[CandidateRun]
    best_by_algorithm: dict[str, CandidateRun]
    baseline: CandidateRun
    selected: CandidateRun
    selected_test_metrics: dict[str, Any]
    selected_test_predictions: np.ndarray
    baseline_test_metrics: dict[str, Any]
    baseline_test_predictions: np.ndarray
    test_actual: np.ndarray
    comparison: pd.DataFrame
    selected_beats_baseline_on_validation: bool


def _aligned_scores(estimator: Any, features: Any) -> np.ndarray:
    """Return one score column per project tone class for PR curves."""
    if hasattr(estimator, "predict_proba"):
        raw_scores = estimator.predict_proba(features)
    else:
        raw_scores = estimator.decision_function(features)
        if raw_scores.ndim == 1:
            raw_scores = np.column_stack([-raw_scores, raw_scores])
    model_classes = [str(label) for label in estimator.classes_]
    if raw_scores.ndim != 2 or raw_scores.shape[1] != len(model_classes):
        raise ValueError("Estimator did not return one score per fitted class.")
    aligned = np.zeros((raw_scores.shape[0], len(CLASS_ORDER)), dtype="float64")
    for model_index, label in enumerate(model_classes):
        if label not in CLASS_ORDER:
            raise ValueError(f"Estimator returned an unknown class: {label}")
        aligned[:, CLASS_ORDER.index(label)] = raw_scores[:, model_index]
    return aligned


def _balanced_sample_weights(labels: np.ndarray) -> np.ndarray:
    """Give each training class equal total weight when the estimator has no class_weight."""
    unique, counts = np.unique(labels, return_counts=True)
    weight_by_class = {
        label: len(labels) / (len(unique) * count)
        for label, count in zip(unique, counts)
    }
    return np.asarray([weight_by_class[label] for label in labels], dtype="float64")


def _candidate(
    algorithm: str,
    parameters: dict[str, Any],
    estimator: Any,
    actual: np.ndarray,
    validation_features: Any,
) -> CandidateRun:
    predictions = estimator.predict(validation_features)
    return CandidateRun(
        algorithm=algorithm,
        parameters=parameters,
        estimator=estimator,
        validation_metrics=evaluate_predictions(actual, predictions),
        validation_predictions=np.asarray(predictions, dtype=str),
        validation_scores=_aligned_scores(estimator, validation_features),
    )


def _validation_row(candidate: CandidateRun) -> dict[str, Any]:
    metrics = candidate.validation_metrics
    row: dict[str, Any] = {
        "algorithm": candidate.algorithm,
        "parameters": str(candidate.parameters),
        "validation_accuracy": metrics["accuracy"],
        "validation_balanced_accuracy": metrics["balanced_accuracy"],
        "validation_macro_precision": metrics["macro_precision"],
        "validation_macro_recall": metrics["macro_recall"],
        "validation_macro_f1": metrics["macro_f1"],
        "validation_weighted_f1": metrics["weighted_f1"],
    }
    for label, class_metrics in metrics["per_class"].items():
        for metric in ("precision", "recall", "f1", "support"):
            row[f"validation_{label}_{metric}"] = class_metrics[metric]
    return row


def run_training_study(
    features: FeatureDataset,
    *,
    logistic_c_values: Sequence[float] = (0.1, 1.0, 10.0),
    linear_svc_c_values: Sequence[float] = (0.1, 1.0, 10.0),
    naive_bayes_alphas: Sequence[float] = (0.1, 1.0, 10.0),
) -> TrainingStudy:
    """Fit candidates on train only, tune on 2024, then test the winner once."""
    validate_feature_artifacts(
        features.matrix,
        features.manifest,
        features.feature_names,
    )
    validate_temporal_splits(features.manifest)
    manifest = features.manifest.reset_index(drop=True)
    train_mask = manifest["split"].eq("train").to_numpy()
    validation_mask = manifest["split"].eq("validation").to_numpy()
    test_mask = manifest["split"].eq("test").to_numpy()
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("Training, validation, and test partitions must all be non-empty.")

    train_features = features.matrix[train_mask]
    validation_features = features.matrix[validation_mask]
    train_labels = manifest.loc[train_mask, "target_tone"].astype(str).to_numpy()
    validation_labels = (
        manifest.loc[validation_mask, "target_tone"].astype(str).to_numpy()
    )
    test_labels = manifest.loc[test_mask, "target_tone"].astype(str).to_numpy()
    for split_name, labels in (
        ("training", train_labels),
        ("validation", validation_labels),
        ("test", test_labels),
    ):
        missing_classes = sorted(set(CLASS_ORDER) - set(labels))
        if missing_classes:
            raise ValueError(
                f"The {split_name} partition lacks classes: "
                + ", ".join(missing_classes)
            )

    baseline_estimator = fit_most_frequent_baseline(train_features, train_labels)
    baseline = _candidate(
        "dummy_most_frequent",
        {"strategy": "most_frequent"},
        baseline_estimator,
        validation_labels,
        validation_features,
    )

    candidates: list[CandidateRun] = []
    for c_value in logistic_c_values:
        estimator = LogisticRegression(
            C=float(c_value),
            class_weight="balanced",
            max_iter=3000,
            random_state=42,
            solver="lbfgs",
        )
        estimator.fit(train_features, train_labels)
        candidates.append(
            _candidate(
                "logistic_regression",
                {"C": float(c_value), "class_weight": "balanced"},
                estimator,
                validation_labels,
                validation_features,
            )
        )

    for c_value in linear_svc_c_values:
        estimator = LinearSVC(
            C=float(c_value),
            class_weight="balanced",
            max_iter=20000,
            random_state=42,
        )
        estimator.fit(train_features, train_labels)
        candidates.append(
            _candidate(
                "linear_svc",
                {"C": float(c_value), "class_weight": "balanced"},
                estimator,
                validation_labels,
                validation_features,
            )
        )

    nonnegative_columns = [
        index
        for index, name in enumerate(features.feature_names)
        if name.startswith(
            ("themes::", "keywords::", "matched_terms::", "tag_missing__")
        )
    ]
    if not nonnegative_columns:
        raise ValueError("No non-negative tag features are available for Naive Bayes.")
    naive_train_features = train_features[:, nonnegative_columns]
    naive_validation_features = validation_features[:, nonnegative_columns]
    if naive_train_features.data.size and naive_train_features.data.min() < 0:
        raise ValueError("Multinomial Naive Bayes requires non-negative input features.")
    sample_weights = _balanced_sample_weights(train_labels)
    for alpha in naive_bayes_alphas:
        estimator = MultinomialNB(alpha=float(alpha))
        estimator.fit(
            naive_train_features,
            train_labels,
            sample_weight=sample_weights,
        )
        candidates.append(
            _candidate(
                "multinomial_nb",
                {
                    "alpha": float(alpha),
                    "class_weight_alternative": "inverse-frequency sample_weight",
                    "feature_scope": "non-negative tag and missingness features only",
                },
                estimator,
                validation_labels,
                naive_validation_features,
            )
        )

    best_by_algorithm = best_candidate_per_algorithm(candidates)
    selected = select_best_trained_model(list(best_by_algorithm.values()))

    # The final test partition is touched only after the validation selection is fixed.
    test_features = features.matrix[test_mask]
    selected_test_predictions = np.asarray(
        selected.estimator.predict(test_features),
        dtype=str,
    )
    selected_test_metrics = evaluate_predictions(
        test_labels,
        selected_test_predictions,
    )
    baseline_test_predictions = np.asarray(
        baseline.estimator.predict(test_features),
        dtype=str,
    )
    baseline_test_metrics = evaluate_predictions(
        test_labels,
        baseline_test_predictions,
    )

    comparison = pd.DataFrame(
        [_validation_row(baseline)]
        + [_validation_row(candidate) for candidate in candidates]
    )
    return TrainingStudy(
        candidates=candidates,
        best_by_algorithm=best_by_algorithm,
        baseline=baseline,
        selected=selected,
        selected_test_metrics=selected_test_metrics,
        selected_test_predictions=selected_test_predictions,
        baseline_test_metrics=baseline_test_metrics,
        baseline_test_predictions=baseline_test_predictions,
        test_actual=test_labels,
        comparison=comparison,
        selected_beats_baseline_on_validation=(
            selected.validation_metrics["macro_f1"]
            > baseline.validation_metrics["macro_f1"]
        ),
    )
