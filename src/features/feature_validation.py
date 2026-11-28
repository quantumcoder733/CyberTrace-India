"""Input and output safeguards for model-ready feature artifacts."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse


REQUIRED_INPUT_COLUMNS = {
    "article_id",
    "date",
    "tone",
    "themes",
    "keywords",
    "matched_terms",
}
ALLOWED_FEATURE_PREFIXES = (
    "themes::",
    "keywords::",
    "matched_terms::",
    "calendar__",
    "tag_missing__",
)
FORBIDDEN_FEATURE_NAMES = {
    "article_id",
    "api_url",
    "date",
    "date_raw",
    "tone",
    "tone_label",
    "priority",
    "country",
    "state",
    "city",
    "continent",
}
MANIFEST_COLUMNS = {"article_id", "publication_date", "target_tone", "split"}


def validate_feature_input(data: pd.DataFrame) -> None:
    """Reject ambiguous schemas, duplicate IDs, invalid dates, and unknown labels."""
    missing = sorted(REQUIRED_INPUT_COLUMNS - set(data.columns))
    if missing:
        raise ValueError("Missing required feature inputs: " + ", ".join(missing))
    if data["article_id"].isna().any() or data["article_id"].duplicated().any():
        raise ValueError("article_id values must be present and unique.")

    dates = pd.to_datetime(data["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("All publication dates must be valid.")

    labels = data["tone"].dropna().astype("string").str.strip().str.lower()
    allowed_labels = {"negative", "neutral", "positive"}
    unknown = sorted(set(labels) - allowed_labels)
    if unknown:
        raise ValueError("Unknown source tone labels: " + ", ".join(unknown))
    if labels.empty:
        raise ValueError("At least one source tone label is required.")


def validate_feature_artifacts(
    matrix: sparse.spmatrix,
    manifest: pd.DataFrame,
    feature_names: Sequence[str],
) -> None:
    """Check matrix alignment and ensure only approved predictors are included."""
    if matrix.shape != (len(manifest), len(feature_names)):
        raise ValueError("Feature matrix dimensions do not align with its manifest.")
    if not sparse.issparse(matrix):
        raise ValueError("Feature matrix must remain sparse.")
    if matrix.data.size and not np.isfinite(matrix.data).all():
        raise ValueError("Feature matrix contains non-finite values.")
    missing_manifest = sorted(MANIFEST_COLUMNS - set(manifest.columns))
    if missing_manifest:
        raise ValueError("Manifest is missing columns: " + ", ".join(missing_manifest))
    if manifest["article_id"].isna().any() or manifest["article_id"].duplicated().any():
        raise ValueError("Manifest article IDs must be present and unique.")
    if manifest["target_tone"].isna().any():
        raise ValueError("The feature manifest must contain labeled target rows only.")

    invalid_names = [
        name
        for name in feature_names
        if name in FORBIDDEN_FEATURE_NAMES
        or not name.startswith(ALLOWED_FEATURE_PREFIXES)
    ]
    if invalid_names:
        raise ValueError(
            "Forbidden or unapproved predictors found: "
            + ", ".join(invalid_names[:10])
        )
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names must be unique.")


def validate_temporal_splits(manifest: pd.DataFrame) -> None:
    """Ensure every row is assigned to the partition dictated by its date."""
    years = pd.to_datetime(manifest["publication_date"], errors="coerce").dt.year
    expected = pd.Series("test", index=manifest.index, dtype="string")
    expected.loc[years.le(2023)] = "train"
    expected.loc[years.eq(2024)] = "validation"
    if years.isna().any() or not expected.eq(manifest["split"]).all():
        raise ValueError("Manifest split labels do not match the chronological split rules.")
