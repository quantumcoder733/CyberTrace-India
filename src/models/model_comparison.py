"""Validation-only model selection with imbalance-aware tie-breaking."""

from collections.abc import Sequence
from typing import Any


def best_candidate_per_algorithm(
    candidates: Sequence[Any],
) -> dict[str, Any]:
    """Keep the strongest validation configuration for each algorithm."""
    best: dict[str, Any] = {}
    for candidate in candidates:
        current = best.get(candidate.algorithm)
        score = (
            candidate.validation_metrics["macro_f1"],
            candidate.validation_metrics["balanced_accuracy"],
            candidate.validation_metrics["weighted_f1"],
        )
        if current is None:
            best[candidate.algorithm] = candidate
            continue
        current_score = (
            current.validation_metrics["macro_f1"],
            current.validation_metrics["balanced_accuracy"],
            current.validation_metrics["weighted_f1"],
        )
        if score > current_score:
            best[candidate.algorithm] = candidate
    return best


def select_best_trained_model(candidates: Sequence[Any]) -> Any:
    """Select a trained candidate using validation metrics only.

    Macro-F1 is primary because it gives the rare neutral class the same
    importance as the dominant negative class. Balanced accuracy and weighted
    F1 break exact macro-F1 ties, in that order.
    """
    if not candidates:
        raise ValueError("No trained model candidates were evaluated.")
    return max(
        candidates,
        key=lambda candidate: (
            candidate.validation_metrics["macro_f1"],
            candidate.validation_metrics["balanced_accuracy"],
            candidate.validation_metrics["weighted_f1"],
        ),
    )
