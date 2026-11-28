"""Plots for LinearSVC coefficients, class errors, and real-record explanations."""

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.evaluator import CLASS_ORDER


def _save(figure: plt.Figure, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def plot_class_coefficients(
    rankings: pd.DataFrame,
    output_path: str | Path,
    *,
    features_per_direction: int = 8,
) -> None:
    """Compare strongest positive and negative coefficient terms per class."""
    figure, axes = plt.subplots(1, len(CLASS_ORDER), figsize=(17, 8), sharex=True)
    for axis, label in zip(axes, CLASS_ORDER):
        subset = rankings.loc[rankings["class"].eq(label)].copy()
        subset = subset.loc[
            subset["rank"].le(features_per_direction)
        ].sort_values("coefficient")
        colors = [
            "#c44e52" if coefficient < 0 else "#4c9f70"
            for coefficient in subset["coefficient"]
        ]
        y = np.arange(len(subset))
        axis.barh(y, subset["coefficient"], color=colors)
        axis.set_yticks(y, subset["feature"], fontsize=6)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(f"{label}: one-vs-rest score")
        axis.set_xlabel("Linear coefficient")
        axis.grid(axis="x", alpha=0.2)
    figure.suptitle("Largest positive and negative LinearSVC coefficients")
    _save(figure, output_path)


def plot_coefficient_comparison(
    all_coefficients: pd.DataFrame,
    output_path: str | Path,
    *,
    feature_count: int = 24,
) -> None:
    """Show how the same feature's coefficient differs across tone classes."""
    importance = all_coefficients.pivot(
        index="feature",
        columns="class",
        values="coefficient",
    ).reindex(columns=CLASS_ORDER)
    selected_features = (
        all_coefficients.groupby("feature")["absolute_coefficient"]
        .max()
        .nlargest(feature_count)
        .index
    )
    values = importance.loc[selected_features]
    bound = float(np.abs(values.to_numpy()).max()) or 1.0
    figure_height = max(6, len(values) * 0.28)
    figure, axis = plt.subplots(figsize=(9, figure_height))
    image = axis.imshow(
        values.to_numpy(),
        aspect="auto",
        cmap="coolwarm",
        vmin=-bound,
        vmax=bound,
    )
    axis.set_xticks(np.arange(len(CLASS_ORDER)), CLASS_ORDER)
    axis.set_yticks(np.arange(len(values)), values.index, fontsize=7)
    axis.set_xlabel("Source-tone class score")
    axis.set_title("Largest absolute coefficients across the three classes")
    figure.colorbar(image, ax=axis, label="Linear coefficient")
    _save(figure, output_path)


def plot_normalized_confusion(
    matrix: Sequence[Sequence[int]],
    output_path: str | Path,
) -> None:
    """Display within-class recall proportions with raw counts for context."""
    counts = np.asarray(matrix, dtype=np.int64)
    if counts.shape != (len(CLASS_ORDER), len(CLASS_ORDER)):
        raise ValueError("Confusion matrix dimensions do not match tone classes.")
    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts,
        row_totals,
        out=np.zeros_like(counts, dtype=np.float64),
        where=row_totals != 0,
    )
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(np.arange(len(CLASS_ORDER)), CLASS_ORDER, rotation=20, ha="right")
    axis.set_yticks(np.arange(len(CLASS_ORDER)), CLASS_ORDER)
    axis.set_xlabel("Predicted source tone")
    axis.set_ylabel("Actual source tone")
    axis.set_title("Final test confusion by actual class\n(row-normalized; count shown)")
    for row in range(len(CLASS_ORDER)):
        for column in range(len(CLASS_ORDER)):
            axis.text(
                column,
                row,
                f"{normalized[row, column]:.1%}\n(n={counts[row, column]:,})",
                ha="center",
                va="center",
                color="white" if normalized[row, column] > 0.5 else "black",
                fontsize=9,
            )
    figure.colorbar(image, ax=axis, label="Proportion of actual class")
    _save(figure, output_path)


def plot_prediction_explanations(
    examples: pd.DataFrame,
    explanations: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Plot local contributions for actual test records selected for explanation."""
    if len(examples) != len(explanations) or examples.empty:
        raise ValueError("Examples and prediction explanations must be non-empty and aligned.")
    count = min(3, len(examples))
    figure, axes = plt.subplots(count, 1, figsize=(12, 4.2 * count), squeeze=False)
    for index in range(count):
        axis = axes[index, 0]
        explanation = explanations[index]
        contributions = [
            {
                **item,
                "direction": direction,
            }
            for direction, key in (
                ("supports", "supporting_features"),
                ("opposes", "opposing_features"),
            )
            for item in explanation[key]
        ]
        contributions = sorted(
            contributions,
            key=lambda item: abs(item["contribution"]),
            reverse=True,
        )[:8]
        contributions.reverse()
        values = [item["contribution"] for item in contributions]
        labels = [item["feature"] for item in contributions]
        colors = ["#4c9f70" if value > 0 else "#c44e52" for value in values]
        y = np.arange(len(values))
        axis.barh(y, values, color=colors)
        axis.set_yticks(y, labels, fontsize=7)
        axis.axvline(0, color="black", linewidth=0.8)
        actual = examples.iloc[index]["actual_tone"]
        predicted = explanation["predicted_source_tone"]
        identifier = str(explanation.get("article_id") or f"record {index + 1}")
        axis.set_title(f"Actual {actual} → predicted {predicted} — {identifier}")
        axis.set_xlabel("Feature contribution to predicted class score")
        axis.grid(axis="x", alpha=0.2)
    figure.suptitle(
        "Local coefficient contributions for selected real test records\n"
        "(not probabilities or causal effects)"
    )
    _save(figure, output_path)
