"""Phrase-preserving vectorization of semicolon-delimited article metadata."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


TAG_COLUMNS = ("themes", "keywords", "matched_terms")


@dataclass(frozen=True)
class TagFeatureResult:
    """Sparse tag features and the vocabulary learned from training articles."""

    matrix: sparse.csr_matrix
    feature_names: list[str]
    vocabularies: dict[str, list[str]]
    vectorizers: dict[str, TfidfVectorizer]
    vectorizer_settings: dict[str, Any]


def split_semicolon_tags(value: object) -> list[str]:
    """Keep each source tag as a phrase rather than splitting it into prose."""
    if pd.isna(value):
        return []
    return [
        normalized
        for token in str(value).split(";")
        if (normalized := " ".join(token.casefold().split()))
    ]


def build_tag_features(
    data: pd.DataFrame,
    training_mask: pd.Series,
    *,
    min_document_frequency: int = 3,
    max_features_per_field: int = 3000,
) -> TagFeatureResult:
    """Fit one TF-IDF vocabulary per tag field using training rows only.

    Fitting separate vectorizers preserves the distinction between themes,
    keywords, and collection-matched terms. Rare tags are filtered to limit
    overfitting and high-cardinality noise.
    """
    if min_document_frequency < 1 or max_features_per_field < 1:
        raise ValueError("Vectorizer limits must be positive integers.")
    missing_columns = [column for column in TAG_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError("Missing tag columns: " + ", ".join(missing_columns))

    mask = np.asarray(training_mask, dtype=bool)
    if len(mask) != len(data) or not mask.any():
        raise ValueError("A non-empty, row-aligned training mask is required.")

    matrices: list[sparse.csr_matrix] = []
    feature_names: list[str] = []
    vocabularies: dict[str, list[str]] = {}
    vectorizers: dict[str, TfidfVectorizer] = {}
    settings: dict[str, Any] = {
        "min_document_frequency": min_document_frequency,
        "max_features_per_field": max_features_per_field,
        "binary_tag_presence": True,
        "vocabulary_fit_scope": "training rows only",
    }

    for column in TAG_COLUMNS:
        documents = data[column].map(
            lambda value: "; ".join(split_semicolon_tags(value))
        ).tolist()
        training_documents = [
            document for document, is_training in zip(documents, mask) if is_training
        ]
        vectorizer = TfidfVectorizer(
            tokenizer=split_semicolon_tags,
            token_pattern=None,
            lowercase=False,
            binary=True,
            min_df=min_document_frequency,
            max_features=max_features_per_field,
            dtype=np.float32,
        )
        try:
            vectorizer.fit(training_documents)
        except ValueError as error:
            raise ValueError(
                f"Could not learn a tag vocabulary from training field '{column}'."
            ) from error

        matrix = vectorizer.transform(documents).tocsr()
        tokens = vectorizer.get_feature_names_out().tolist()
        matrices.append(matrix)
        feature_names.extend(f"{column}::{token}" for token in tokens)
        vocabularies[column] = tokens
        vectorizers[column] = vectorizer

    return TagFeatureResult(
        matrix=sparse.hstack(matrices, format="csr", dtype=np.float32),
        feature_names=feature_names,
        vocabularies=vocabularies,
        vectorizers=vectorizers,
        vectorizer_settings=settings,
    )


def transform_tag_features(
    data: pd.DataFrame,
    vectorizers: dict[str, TfidfVectorizer],
) -> tuple[sparse.csr_matrix, list[str]]:
    """Transform article tags with saved training vocabularies and IDF weights."""
    missing_columns = [column for column in TAG_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError("Missing tag columns: " + ", ".join(missing_columns))
    missing_vectorizers = [column for column in TAG_COLUMNS if column not in vectorizers]
    if missing_vectorizers:
        raise ValueError(
            "Missing fitted tag vectorizers: " + ", ".join(missing_vectorizers)
        )

    matrices: list[sparse.csr_matrix] = []
    feature_names: list[str] = []
    for column in TAG_COLUMNS:
        documents = data[column].map(
            lambda value: "; ".join(split_semicolon_tags(value))
        )
        vectorizer = vectorizers[column]
        matrices.append(vectorizer.transform(documents).tocsr())
        feature_names.extend(
            f"{column}::{token}"
            for token in vectorizer.get_feature_names_out().tolist()
        )
    return sparse.hstack(matrices, format="csr", dtype=np.float32), feature_names
