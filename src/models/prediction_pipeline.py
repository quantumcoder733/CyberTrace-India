"""Reusable raw-metadata inference using the saved training vocabulary."""

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import load_npz
from sklearn.svm import LinearSVC

from src.features.feature_builder import DEFAULT_INPUT_PATH, DEFAULT_OUTPUT_DIR
from src.features.feature_validation import validate_temporal_splits
from src.features.temporal_features import (
    TEMPORAL_FEATURE_NAMES,
    build_temporal_features,
    transform_temporal_features,
)
from src.features.text_features import (
    TAG_COLUMNS,
    build_tag_features,
    transform_tag_features,
)
from src.models.evaluator import CLASS_ORDER


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "trained"
    / "selected_tone_model.joblib"
)
DEFAULT_PIPELINE_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "trained"
    / "selected_tone_prediction_pipeline.joblib"
)

OPTIONAL_INPUT_COLUMNS = set(TAG_COLUMNS)
ALLOWED_INPUT_COLUMNS = OPTIONAL_INPUT_COLUMNS | {
    "date",
    "publication_date",
    "article_id",
}
FORBIDDEN_INPUT_COLUMNS = {
    "tone",
    "tone_label",
    "target_tone",
    "predicted_tone",
    "priority",
    "split",
}


def _assemble_feature_matrix(
    records: pd.DataFrame,
    *,
    vectorizers: dict[str, Any],
    feature_names: list[str],
    year_mean: float,
    year_scale: float,
) -> sparse.csr_matrix:
    """Apply saved text and temporal transformations in the trained column order."""
    tag_matrix, tag_names = transform_tag_features(records, vectorizers)
    dates = pd.to_datetime(records["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Every prediction record must have a valid date.")
    calendar = transform_temporal_features(dates, year_mean, year_scale)
    calendar_names = list(TEMPORAL_FEATURE_NAMES)
    calendar_matrix = sparse.csr_matrix(
        calendar.to_numpy(dtype=np.float32),
        dtype=np.float32,
    )
    missing_tags = records[list(TAG_COLUMNS)].isna().astype("float32")
    missing_tags.columns = [f"tag_missing__{column}" for column in TAG_COLUMNS]
    missing_matrix = sparse.csr_matrix(
        missing_tags.to_numpy(dtype=np.float32),
        dtype=np.float32,
    )
    actual_feature_names = (
        tag_names + calendar_names + list(missing_tags.columns)
    )
    if actual_feature_names != feature_names:
        raise ValueError(
            "Saved vocabulary or feature order does not match the selected model."
        )
    matrix = sparse.hstack(
        [tag_matrix, calendar_matrix, missing_matrix],
        format="csr",
        dtype=np.float32,
    )
    matrix.eliminate_zeros()
    if matrix.shape[1] != len(feature_names):
        raise ValueError("Transformed feature width does not match the saved model.")
    return matrix


def prepare_prediction_bundle(
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    output_path: str | Path = DEFAULT_PIPELINE_PATH,
    processed_data_path: str | Path = DEFAULT_INPUT_PATH,
    feature_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Attach train-fitted vectorizers after proving they recreate Phase 06 features.

    This fits only the original training-partition TF-IDF preprocessing, not a
    classifier. The selected LinearSVC is loaded unchanged from its saved artifact.
    """
    model_file = Path(model_path)
    output_file = Path(output_path)
    data = pd.read_csv(
        processed_data_path,
        dtype={"article_id": "string"},
        low_memory=False,
    )
    feature_root = Path(feature_dir)
    feature_metadata = json.loads(
        (feature_root / "news_tone_feature_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    expected_matrix = load_npz(
        feature_root / "news_tone_features.npz"
    ).tocsr()
    expected_manifest = pd.read_csv(
        feature_root / "news_tone_manifest.csv",
        dtype={"article_id": "string"},
    )
    bundle: dict[str, Any] = joblib.load(model_file)
    estimator = bundle.get("estimator")
    if not isinstance(estimator, LinearSVC):
        raise ValueError("The saved estimator is not the selected LinearSVC model.")
    if tuple(str(label) for label in estimator.classes_) != CLASS_ORDER:
        raise ValueError("The saved model classes do not match the project class order.")
    if bundle.get("feature_names") != feature_metadata.get("feature_names"):
        raise ValueError("Model and feature metadata have different feature orders.")

    labels = data["tone"].astype("string").str.strip().str.lower()
    labeled_mask = labels.notna()
    labeled = data.loc[labeled_mask].copy().reset_index(drop=True)
    labeled["target_tone"] = labels.loc[labeled_mask].reset_index(drop=True)
    dates = pd.to_datetime(labeled["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Processed source data contains invalid prediction dates.")
    training_mask = dates.dt.year.le(2023)
    if not training_mask.any():
        raise ValueError("No training-period records are available for preprocessing.")
    validate_temporal_splits(expected_manifest)

    vectorizer_settings = feature_metadata["tag_vectorizer"]
    tag_features = build_tag_features(
        labeled,
        training_mask,
        min_document_frequency=int(vectorizer_settings["min_document_frequency"]),
        max_features_per_field=int(vectorizer_settings["max_features_per_field"]),
    )
    temporal = build_temporal_features(dates, training_mask)
    missing_tags = labeled[list(TAG_COLUMNS)].isna().astype("float32")
    missing_tags.columns = [f"tag_missing__{column}" for column in TAG_COLUMNS]
    reconstructed = sparse.hstack(
        [
            tag_features.matrix,
            sparse.csr_matrix(
                temporal.values.to_numpy(dtype=np.float32),
                dtype=np.float32,
            ),
            sparse.csr_matrix(
                missing_tags.to_numpy(dtype=np.float32),
                dtype=np.float32,
            ),
        ],
        format="csr",
        dtype=np.float32,
    )
    rebuilt_names = (
        tag_features.feature_names
        + list(TEMPORAL_FEATURE_NAMES)
        + list(missing_tags.columns)
    )
    if rebuilt_names != bundle["feature_names"]:
        raise ValueError("Rebuilt training vocabulary differs from the saved model.")
    if reconstructed.shape != expected_matrix.shape:
        raise ValueError("Rebuilt preprocessing dimensions differ from Phase 06 features.")
    expected_ids = expected_manifest["article_id"].astype("string").reset_index(drop=True)
    rebuilt_ids = labeled["article_id"].astype("string").reset_index(drop=True)
    if not expected_ids.equals(rebuilt_ids):
        raise ValueError("Source rows are not aligned with the saved feature manifest.")
    difference = (reconstructed - expected_matrix).tocsr()
    difference.eliminate_zeros()
    maximum_difference = (
        float(np.max(np.abs(difference.data))) if difference.nnz else 0.0
    )
    if maximum_difference > 1e-6:
        raise ValueError(
            "Rebuilt preprocessing does not reproduce the saved feature matrix "
            f"(max absolute difference {maximum_difference:.3g})."
        )

    bundle["preprocessor"] = {
        "tag_vectorizers": tag_features.vectorizers,
        "tag_columns": list(TAG_COLUMNS),
        "feature_names": rebuilt_names,
        "year_mean": temporal.year_mean,
        "year_scale": temporal.year_scale,
        "vectorizer_settings": vectorizer_settings,
        "fit_scope": "labeled training rows through 2023 only",
        "verified_against_phase_06_matrix": True,
        "maximum_matrix_difference": maximum_difference,
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_file.with_suffix(output_file.suffix + ".tmp")
    joblib.dump(bundle, temporary_output, compress=3)
    os.replace(temporary_output, output_file)
    return {
        "pipeline_path": output_file,
        "feature_count": reconstructed.shape[1],
        "row_count": reconstructed.shape[0],
        "maximum_matrix_difference": maximum_difference,
        "fit_scope": bundle["preprocessor"]["fit_scope"],
    }


def _normalize_records(
    records: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        frame = records.copy()
    elif isinstance(records, Mapping):
        frame = pd.DataFrame([dict(records)])
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        if not records or not all(isinstance(row, Mapping) for row in records):
            raise ValueError("Prediction input must contain one or more metadata records.")
        frame = pd.DataFrame.from_records(records)
    else:
        raise ValueError(
            "Prediction input must be a metadata mapping, a DataFrame, or a list of mappings."
        )
    if len(frame) == 0:
        raise ValueError("At least one prediction record is required.")
    if frame.columns.duplicated().any():
        raise ValueError("Prediction input contains duplicate column names.")
    if "date" in frame.columns and "publication_date" in frame.columns:
        raise ValueError("Provide either 'date' or 'publication_date', not both.")
    if "publication_date" in frame.columns:
        frame = frame.rename(columns={"publication_date": "date"})

    forbidden = sorted(FORBIDDEN_INPUT_COLUMNS.intersection(frame.columns))
    if forbidden:
        raise ValueError(
            "Prediction input must not contain target or selection fields: "
            + ", ".join(forbidden)
        )
    unsupported = sorted(set(frame.columns) - ALLOWED_INPUT_COLUMNS)
    if unsupported:
        raise ValueError(
            "Unsupported prediction metadata columns: " + ", ".join(unsupported)
        )
    if "date" not in frame.columns:
        raise ValueError("Prediction input requires a valid 'date'.")
    for column in TAG_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
        invalid_values = []
        for index, value in frame[column].items():
            missing = pd.isna(value)
            if isinstance(missing, (bool, np.bool_)) and missing:
                continue
            if not isinstance(value, str):
                invalid_values.append(index)
        if invalid_values:
            raise ValueError(
                f"Optional metadata field '{column}' must contain strings or missing values."
            )
    parsed_dates = pd.to_datetime(frame["date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Prediction input contains a missing or invalid date.")
    frame["date"] = parsed_dates
    return frame.reset_index(drop=True)


class TonePredictionPipeline:
    """Predict and explain source-tone labels from ordinary metadata fields."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        estimator = bundle.get("estimator")
        preprocessor = bundle.get("preprocessor")
        if not isinstance(estimator, LinearSVC):
            raise ValueError("Prediction pipeline requires the saved LinearSVC model.")
        if not isinstance(preprocessor, dict) or not preprocessor.get(
            "verified_against_phase_06_matrix"
        ):
            raise ValueError(
                "Saved bundle has no verified fitted text preprocessor; run "
                "prepare_prediction_bundle first."
            )
        self.estimator: LinearSVC = estimator
        self.feature_names: list[str] = bundle["feature_names"]
        if preprocessor.get("feature_names") != self.feature_names:
            raise ValueError("Model and preprocessor feature orders do not match.")
        if len(self.feature_names) != self.estimator.coef_.shape[1]:
            raise ValueError("Saved model coefficient width does not match features.")
        if tuple(str(label) for label in self.estimator.classes_) != CLASS_ORDER:
            raise ValueError("Saved model class order does not match the pipeline.")
        self.preprocessor = preprocessor

    @classmethod
    def load(cls, pipeline_path: str | Path = DEFAULT_PIPELINE_PATH) -> "TonePredictionPipeline":
        """Load the selected estimator and its train-fitted preprocessing objects."""
        return cls(joblib.load(pipeline_path))

    def transform(
        self,
        records: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]],
    ) -> tuple[pd.DataFrame, sparse.csr_matrix]:
        frame = _normalize_records(records)
        matrix = _assemble_feature_matrix(
            frame,
            vectorizers=self.preprocessor["tag_vectorizers"],
            feature_names=self.feature_names,
            year_mean=float(self.preprocessor["year_mean"]),
            year_scale=float(self.preprocessor["year_scale"]),
        )
        return frame, matrix

    def predict(
        self,
        records: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]],
        *,
        top_features: int = 5,
    ) -> list[dict[str, Any]]:
        """Return source-tone labels, raw SVM scores, and local feature evidence."""
        if top_features < 0:
            raise ValueError("top_features must be zero or a positive integer.")
        frame, matrix = self.transform(records)
        predictions = self.estimator.predict(matrix)
        scores = self.estimator.decision_function(matrix)
        results: list[dict[str, Any]] = []
        for row_index, predicted in enumerate(predictions):
            class_index = CLASS_ORDER.index(str(predicted))
            row = matrix.getrow(row_index)
            contributions = (
                np.asarray(row.multiply(self.estimator.coef_[class_index]).toarray())
                .ravel()
            )
            active = np.flatnonzero(contributions)
            positive_indices = sorted(
                (index for index in active if contributions[index] > 0),
                key=lambda index: contributions[index],
                reverse=True,
            )[:top_features]
            negative_indices = sorted(
                (index for index in active if contributions[index] < 0),
                key=lambda index: contributions[index],
            )[:top_features]
            results.append(
                {
                    "article_id": (
                        None
                        if pd.isna(frame.loc[row_index, "article_id"])
                        else str(frame.loc[row_index, "article_id"])
                    )
                    if "article_id" in frame.columns
                    else None,
                    "predicted_source_tone": str(predicted),
                    "decision_scores": {
                        label: float(scores[row_index, index])
                        for index, label in enumerate(CLASS_ORDER)
                    },
                    "decision_scores_are_probabilities": False,
                    "predicted_class_intercept": float(
                        self.estimator.intercept_[class_index]
                    ),
                    "active_feature_count": int(row.nnz),
                    "supporting_features": [
                        {
                            "feature": self.feature_names[index],
                            "contribution": float(contributions[index]),
                        }
                        for index in positive_indices
                    ],
                    "opposing_features": [
                        {
                            "feature": self.feature_names[index],
                            "contribution": float(contributions[index]),
                        }
                        for index in negative_indices
                    ],
                    "confidence_caveat": (
                        "Decision scores are uncalibrated margins, not probabilities. "
                        "Source tone labels are weak labels; neutral-class test support "
                        "was only 37."
                    ),
                    "model_limitation": (
                        "This reproduces source-provided tone metadata; it is not "
                        "validated sentiment analysis, cybercrime prediction, or fraud detection."
                    ),
                }
            )
        return results

