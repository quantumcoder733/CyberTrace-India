"""Build reproducible, leakage-aware features for weak-label tone prediction."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import save_npz

from src.features.feature_validation import (
    validate_feature_artifacts,
    validate_feature_input,
    validate_temporal_splits,
)
from src.features.temporal_features import build_temporal_features
from src.features.text_features import build_tag_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cybercrime_cleaned.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "features"
SPLIT_RULES = {
    "train": "publication year <= 2023",
    "validation": "publication year == 2024",
    "test": "publication year >= 2025",
}


@dataclass(frozen=True)
class FeatureDataset:
    """In-memory model-ready matrix and its aligned metadata."""

    matrix: sparse.csr_matrix
    manifest: pd.DataFrame
    feature_names: list[str]
    metadata: dict[str, Any]


def _temporal_split(years: pd.Series) -> pd.Series:
    """Assign fixed, forward-in-time partitions without random row mixing."""
    split = pd.Series("test", index=years.index, dtype="string")
    split.loc[years.le(2023)] = "train"
    split.loc[years.eq(2024)] = "validation"
    return split


def build_feature_dataset(
    data: pd.DataFrame,
    *,
    min_document_frequency: int = 3,
    max_features_per_field: int = 3000,
) -> FeatureDataset:
    """Create tag and calendar features, excluding records without source labels."""
    validate_feature_input(data)
    source_rows = len(data)
    labels = data["tone"].astype("string").str.strip().str.lower()
    labeled_mask = labels.notna()
    labeled = data.loc[labeled_mask].copy().reset_index(drop=True)
    labeled["target_tone"] = labels.loc[labeled_mask].reset_index(drop=True)
    labeled_dates = pd.to_datetime(labeled["date"], errors="raise")
    years = labeled_dates.dt.year
    splits = _temporal_split(years)
    training_mask = splits.eq("train")
    if not training_mask.any():
        raise ValueError("No labeled training rows exist in years through 2023.")

    tag_features = build_tag_features(
        labeled,
        training_mask,
        min_document_frequency=min_document_frequency,
        max_features_per_field=max_features_per_field,
    )
    temporal = build_temporal_features(labeled_dates, training_mask)
    temporal_matrix = sparse.csr_matrix(
        temporal.values.to_numpy(dtype=np.float32),
        dtype=np.float32,
    )
    missing_tags = labeled[["themes", "keywords", "matched_terms"]].isna().astype(
        "float32"
    )
    missing_tags.columns = [
        f"tag_missing__{column}" for column in missing_tags.columns
    ]
    missing_tag_matrix = sparse.csr_matrix(
        missing_tags.to_numpy(dtype=np.float32),
        dtype=np.float32,
    )
    matrix = sparse.hstack(
        [tag_features.matrix, temporal_matrix, missing_tag_matrix],
        format="csr",
        dtype=np.float32,
    )
    feature_names = (
        tag_features.feature_names
        + list(temporal.values.columns)
        + list(missing_tags.columns)
    )
    manifest = pd.DataFrame(
        {
            "article_id": labeled["article_id"].astype("string"),
            "publication_date": labeled_dates.dt.strftime("%Y-%m-%d"),
            "target_tone": labeled["target_tone"],
            "split": splits,
        }
    ).reset_index(drop=True)
    validate_feature_artifacts(matrix, manifest, feature_names)
    validate_temporal_splits(manifest)

    split_counts: dict[str, Any] = {}
    for split_name in ("train", "validation", "test"):
        split_mask = manifest["split"].eq(split_name)
        split_counts[split_name] = {
            "rows": int(split_mask.sum()),
            "class_counts": {
                str(label): int(count)
                for label, count in manifest.loc[split_mask, "target_tone"]
                .value_counts()
                .sort_index()
                .items()
            },
        }

    metadata: dict[str, Any] = {
        "task": "predict source-provided coarse tone label from article metadata",
        "target_column": "target_tone",
        "input_path": str(DEFAULT_INPUT_PATH),
        "source_rows": source_rows,
        "labeled_rows": len(manifest),
        "missing_target_rows_excluded_from_feature_matrix": source_rows - len(manifest),
        "source_label_counts": {
            str(label): int(count)
            for label, count in manifest["target_tone"].value_counts().sort_index().items()
        },
        "split_rules": SPLIT_RULES,
        "split_counts": split_counts,
        "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "feature_names": feature_names,
        "tag_vectorizer": tag_features.vectorizer_settings,
        "tag_vocabulary_sizes": {
            column: len(tokens)
            for column, tokens in tag_features.vocabularies.items()
        },
        "tag_missing_counts": {
            column: int(labeled[column].isna().sum())
            for column in ("themes", "keywords", "matched_terms")
        },
        "missing_tag_handling": (
            "Missing tag cells are vectorized as empty tag sets and represented by "
            "separate calendar-independent missingness indicator features."
        ),
        "calendar_scaling": {
            "year_mean_fit_on_training_rows": temporal.year_mean,
            "year_standard_deviation_fit_on_training_rows": temporal.year_scale,
        },
        "excluded_predictor_columns": [
            "tone",
            "tone_label",
            "priority",
            "article_id",
            "api_url",
            "date",
            "date_raw",
            "country",
            "state",
            "city",
            "continent",
            "organisations",
            "places",
        ],
        "model_training_performed": False,
    }
    return FeatureDataset(matrix, manifest, feature_names, metadata)


def save_feature_dataset(
    dataset: FeatureDataset,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Persist sparse predictors, row/target manifest, and reproducibility metadata."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    matrix_path = root / "news_tone_features.npz"
    manifest_path = root / "news_tone_manifest.csv"
    metadata_path = root / "news_tone_feature_metadata.json"
    save_npz(matrix_path, dataset.matrix, compressed=True)
    dataset.manifest.to_csv(manifest_path, index=False)
    metadata_path.write_text(
        json.dumps(dataset.metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "matrix_path": matrix_path,
        "manifest_path": manifest_path,
        "metadata_path": metadata_path,
    }


def run_feature_pipeline(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[FeatureDataset, dict[str, Path]]:
    """Load the processed sample and create its reproducible feature artifacts."""
    data = pd.read_csv(input_path, dtype={"article_id": "string"}, low_memory=False)
    dataset = build_feature_dataset(data)
    dataset.metadata["input_path"] = str(Path(input_path).resolve())
    paths = save_feature_dataset(dataset, output_dir)
    return dataset, paths


if __name__ == "__main__":
    result, output_paths = run_feature_pipeline()
    print(
        f"Prepared {result.matrix.shape[0]} labeled rows with "
        f"{result.matrix.shape[1]} features (no model trained)."
    )
    for output_path in output_paths.values():
        print(output_path)
