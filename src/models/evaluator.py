"""Consistent classification metrics and reports for the fixed three classes."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


CLASS_ORDER = ("negative", "neutral", "positive")


def evaluate_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, Any]:
    """Return overall and per-class metrics with explicit zero-division handling."""
    actual = np.asarray(actual, dtype=str)
    predicted = np.asarray(predicted, dtype=str)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted labels must have the same shape.")
    if actual.size == 0:
        raise ValueError("At least one labeled evaluation row is required.")
    unknown = (set(actual) | set(predicted)) - set(CLASS_ORDER)
    if unknown:
        raise ValueError("Unexpected tone labels: " + ", ".join(sorted(unknown)))

    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=list(CLASS_ORDER),
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(CLASS_ORDER)
    }
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_precision": float(
            precision_recall_fscore_support(
                actual,
                predicted,
                labels=list(CLASS_ORDER),
                average="macro",
                zero_division=0,
            )[0]
        ),
        "macro_recall": float(
            precision_recall_fscore_support(
                actual,
                predicted,
                labels=list(CLASS_ORDER),
                average="macro",
                zero_division=0,
            )[1]
        ),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=list(CLASS_ORDER),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                actual,
                predicted,
                labels=list(CLASS_ORDER),
                average="weighted",
                zero_division=0,
            )
        ),
        "per_class": per_class,
        "classification_report": classification_report(
            actual,
            predicted,
            labels=list(CLASS_ORDER),
            target_names=list(CLASS_ORDER),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=list(CLASS_ORDER),
        ).tolist(),
    }
