"""Clear, consistent plots for validation comparisons and final test results."""

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.models.evaluator import CLASS_ORDER


MODEL_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")


def _save_figure(figure: plt.Figure, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(target, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_class_distribution(
    manifest: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Show observed class counts in each chronological partition."""
    split_order = ("train", "validation", "test")
    counts = pd.crosstab(manifest["split"], manifest["target_tone"]).reindex(
        index=split_order,
        columns=CLASS_ORDER,
        fill_value=0,
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    x = np.arange(len(split_order))
    width = 0.24
    for index, label in enumerate(CLASS_ORDER):
        bars = axis.bar(
            x + (index - 1) * width,
            counts[label].to_numpy(),
            width,
            label=label,
            color=MODEL_COLORS[index],
        )
        axis.bar_label(bars, padding=2, fontsize=8)
    axis.set_xticks(x, split_order)
    axis.set_ylabel("Labeled article records")
    axis.set_title("Source-tone label counts by chronological partition")
    axis.legend(title="Source label")
    _save_figure(figure, output_path)


def plot_validation_model_comparison(
    summary: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Compare validation macro-F1 and balanced accuracy, not accuracy alone."""
    names = summary["algorithm"].tolist()
    x = np.arange(len(names))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 5))
    macro = axis.bar(
        x - width / 2,
        summary["validation_macro_f1"],
        width,
        label="Macro F1 (selection metric)",
        color="#1f77b4",
    )
    balanced = axis.bar(
        x + width / 2,
        summary["validation_balanced_accuracy"],
        width,
        label="Balanced accuracy",
        color="#ff7f0e",
    )
    axis.bar_label(macro, fmt="%.3f", padding=2, fontsize=8)
    axis.bar_label(balanced, fmt="%.3f", padding=2, fontsize=8)
    axis.set_xticks(x, names, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Validation score")
    axis.set_title("Validation comparison — best configuration per algorithm")
    axis.legend()
    _save_figure(figure, output_path)


def plot_validation_per_class_f1(
    reports: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Make minority-class performance visible for each validation candidate."""
    names = list(reports)
    x = np.arange(len(CLASS_ORDER))
    width = 0.8 / max(len(names), 1)
    figure, axis = plt.subplots(figsize=(10, 5))
    for index, name in enumerate(names):
        values = [reports[name]["per_class"][label]["f1"] for label in CLASS_ORDER]
        offset = (index - (len(names) - 1) / 2) * width
        axis.bar(
            x + offset,
            values,
            width,
            label=name,
            color=MODEL_COLORS[index % len(MODEL_COLORS)],
        )
    axis.set_xticks(x, CLASS_ORDER)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Validation F1")
    axis.set_title("Validation F1 by source-tone class")
    axis.legend(fontsize=8)
    _save_figure(figure, output_path)


def plot_validation_precision_recall(
    actual: np.ndarray,
    score_by_model: dict[str, np.ndarray],
    output_path: str | Path,
) -> None:
    """Compare one-vs-rest precision-recall curves on validation data only."""
    figure, axes = plt.subplots(1, len(CLASS_ORDER), figsize=(15, 4.8), sharey=True)
    for class_index, (axis, label) in enumerate(zip(axes, CLASS_ORDER)):
        binary_actual = np.asarray(actual) == label
        for model_index, (name, scores) in enumerate(score_by_model.items()):
            class_scores = scores[:, class_index]
            precision, recall, _ = precision_recall_curve(
                binary_actual,
                class_scores,
            )
            average_precision = average_precision_score(
                binary_actual,
                class_scores,
            )
            axis.plot(
                recall,
                precision,
                label=f"{name} (AP={average_precision:.3f})",
                color=MODEL_COLORS[model_index % len(MODEL_COLORS)],
            )
        prevalence = float(binary_actual.mean())
        axis.axhline(
            prevalence,
            linestyle=":",
            color="gray",
            label=f"Prevalence={prevalence:.3f}",
        )
        axis.set_title(f"{label} vs. rest")
        axis.set_xlabel("Recall")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Precision")
    axes[-1].legend(fontsize=7, loc="lower left")
    figure.suptitle("Validation one-vs-rest precision-recall curves")
    _save_figure(figure, output_path)


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    output_path: str | Path,
    *,
    title: str,
) -> None:
    """Plot raw confusion counts; rows are actual and columns are predicted."""
    values = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(values, cmap="Blues")
    axis.set_xticks(np.arange(len(CLASS_ORDER)), CLASS_ORDER, rotation=25, ha="right")
    axis.set_yticks(np.arange(len(CLASS_ORDER)), CLASS_ORDER)
    axis.set_xlabel("Predicted source tone")
    axis.set_ylabel("Actual source tone")
    axis.set_title(title)
    threshold = values.max() / 2 if values.size else 0
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(
                column,
                row,
                f"{int(values[row, column]):,}",
                ha="center",
                va="center",
                color="white" if values[row, column] > threshold else "black",
            )
    figure.colorbar(image, ax=axis, label="Article records")
    _save_figure(figure, output_path)
