"""Coefficient and local-contribution analysis for the selected LinearSVC."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

from src.models.evaluator import CLASS_ORDER


def build_coefficient_tables(
    estimator: LinearSVC,
    feature_names: list[str],
    *,
    top_n: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all linear weights and separate strongest positive/negative weights."""
    if top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    if tuple(str(label) for label in estimator.classes_) != CLASS_ORDER:
        raise ValueError("Estimator class order does not match the project tone labels.")
    if estimator.coef_.shape != (len(CLASS_ORDER), len(feature_names)):
        raise ValueError("Feature names do not align with LinearSVC coefficients.")

    all_rows = []
    ranked_rows = []
    for class_index, label in enumerate(CLASS_ORDER):
        coefficients = estimator.coef_[class_index]
        for feature, coefficient in zip(feature_names, coefficients):
            all_rows.append(
                {
                    "class": label,
                    "feature": feature,
                    "coefficient": float(coefficient),
                    "absolute_coefficient": float(abs(coefficient)),
                }
            )
        positive = np.flatnonzero(coefficients > 0)
        negative = np.flatnonzero(coefficients < 0)
        positive = sorted(positive, key=lambda index: coefficients[index], reverse=True)
        negative = sorted(negative, key=lambda index: coefficients[index])[:top_n]
        for direction, indices in (
            ("positive", positive[:top_n]),
            ("negative", negative),
        ):
            for rank, feature_index in enumerate(indices, start=1):
                ranked_rows.append(
                    {
                        "class": label,
                        "direction": direction,
                        "rank": rank,
                        "feature": feature_names[feature_index],
                        "coefficient": float(coefficients[feature_index]),
                    }
                )
    return pd.DataFrame(all_rows), pd.DataFrame(ranked_rows)


def confusion_pair_counts(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> pd.DataFrame:
    """Summarize true-to-predicted class pairs without making causal claims."""
    actual = np.asarray(actual, dtype=str)
    predicted = np.asarray(predicted, dtype=str)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted labels must have the same shape.")
    frame = pd.DataFrame({"actual": actual, "predicted": predicted})
    return (
        frame.groupby(["actual", "predicted"], observed=False)
        .size()
        .rename("records")
        .reset_index()
        .sort_values(["actual", "records", "predicted"], ascending=[True, False, True])
        .reset_index(drop=True)
    )


def select_actual_test_examples(
    frame: pd.DataFrame,
    *,
    max_per_error_pair: int = 2,
) -> pd.DataFrame:
    """Select deterministic real test rows to illustrate common error pairs."""
    if max_per_error_pair < 1:
        raise ValueError("max_per_error_pair must be positive.")
    required = {"article_id", "actual_tone", "predicted_tone"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Test example frame is missing columns: " + ", ".join(missing))

    chosen: list[int] = []
    errors = frame.loc[frame["actual_tone"].ne(frame["predicted_tone"])]
    for _, group in errors.groupby(["actual_tone", "predicted_tone"], sort=True):
        chosen.extend(group.index[:max_per_error_pair].tolist())
    for label in CLASS_ORDER:
        correct = frame.loc[
            frame["actual_tone"].eq(label) & frame["predicted_tone"].eq(label)
        ]
        if not correct.empty:
            chosen.append(correct.index[0])
    return frame.loc[list(dict.fromkeys(chosen))].reset_index(drop=True)


def prediction_contribution_summary(
    explanation: dict[str, Any],
) -> list[dict[str, Any]]:
    """Flatten supporting and opposing contributions for visual summaries."""
    return [
        {**feature, "direction": direction}
        for direction, key in (
            ("supports", "supporting_features"),
            ("opposes", "opposing_features"),
        )
        for feature in explanation[key]
    ]
