"""Simple baselines that set a minimum bar for imbalanced classification."""

from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier


def fit_most_frequent_baseline(
    features: Any,
    labels: np.ndarray,
) -> DummyClassifier:
    """Fit a majority-class baseline using training rows only."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(features, labels)
    return model
