"""Load a saved estimator and replay predictions on existing pipeline features."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.features.feature_builder import FeatureDataset


def predict_from_feature_dataset(
    model_path: str | Path,
    features: FeatureDataset,
) -> np.ndarray:
    """Predict only when matrix width and exact feature ordering match the bundle."""
    bundle: dict[str, Any] = joblib.load(model_path)
    if features.feature_names != bundle["feature_names"]:
        raise ValueError("Feature names/order do not match the saved model.")
    if features.matrix.shape[1] != bundle["feature_width"]:
        raise ValueError("Feature width does not match the saved model.")
    if not sparse.issparse(features.matrix):
        raise ValueError("Prediction input must be a sparse feature matrix.")
    return np.asarray(bundle["estimator"].predict(features.matrix), dtype=str)


def prediction_frame(
    features: FeatureDataset,
    predictions: np.ndarray,
) -> pd.DataFrame:
    """Align predictions with the existing pipeline's IDs, labels, and splits."""
    if len(predictions) != len(features.manifest):
        raise ValueError("Prediction count does not align with the feature manifest.")
    frame = features.manifest.copy()
    frame["predicted_tone"] = predictions
    return frame
