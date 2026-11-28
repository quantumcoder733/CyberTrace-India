"""Tests for leakage-aware, sparse article-metadata feature preparation."""

import tempfile
import unittest

import pandas as pd
from scipy import sparse
from scipy.sparse import load_npz

from src.features.feature_builder import (
    build_feature_dataset,
    save_feature_dataset,
)
from src.features.feature_validation import (
    validate_feature_artifacts,
    validate_feature_input,
    validate_temporal_splits,
)


def make_feature_data() -> pd.DataFrame:
    """Create a small fixture with three time partitions and weak source labels."""
    rows = []
    records = [
        ("2020-01-03", "negative"),
        ("2021-02-04", "positive"),
        ("2022-03-05", "neutral"),
        ("2023-04-06", "negative"),
        ("2023-05-07", "positive"),
        ("2023-06-08", "neutral"),
        ("2024-01-09", "negative"),
        ("2024-02-10", "positive"),
        ("2024-03-11", "neutral"),
        ("2025-01-12", "negative"),
        ("2025-02-13", "positive"),
        ("2025-03-14", "neutral"),
        ("2025-04-15", None),
    ]
    for index, (date, tone) in enumerate(records):
        test_only = index >= 9
        rows.append(
            {
                "article_id": f"article-{index}",
                "date": date,
                "tone": tone,
                "tone_label": "very_neg" if tone == "negative" else "slight_pos",
                "priority": 8,
                "themes": (
                    None if index == 9 else
                    "training theme" if not test_only else "future-only theme"
                ),
                "keywords": (
                    "training keyword" if not test_only else "future-only keyword"
                ),
                "matched_terms": (
                    "cybercrime" if not test_only else "future-only matched term"
                ),
                "api_url": f"https://example.test/{index}",
            }
        )
    return pd.DataFrame(rows)


class FeatureBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = make_feature_data()

    def test_feature_generation_and_temporal_partitions(self) -> None:
        result = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )

        self.assertEqual(result.matrix.shape[0], 12)
        self.assertEqual(len(result.manifest), 12)
        self.assertEqual(
            result.metadata["missing_target_rows_excluded_from_feature_matrix"], 1
        )
        self.assertEqual(
            result.manifest["split"].value_counts().to_dict(),
            {"train": 6, "validation": 3, "test": 3},
        )
        validate_temporal_splits(result.manifest)

    def test_semicolon_tags_are_encoded_as_field_specific_categories(self) -> None:
        result = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )
        self.assertIn("themes::training theme", result.feature_names)
        self.assertIn("keywords::training keyword", result.feature_names)
        self.assertIn("matched_terms::cybercrime", result.feature_names)

    def test_missing_tags_have_explicit_indicators(self) -> None:
        result = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )
        theme_missing = result.feature_names.index("tag_missing__themes")
        self.assertEqual(float(result.matrix[9, theme_missing]), 1.0)
        self.assertEqual(result.metadata["tag_missing_counts"]["themes"], 1)

    def test_held_out_tag_values_do_not_enter_training_vocabulary(self) -> None:
        result = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )
        self.assertFalse(
            any("future-only" in name for name in result.feature_names)
        )
        self.assertEqual(
            result.metadata["tag_vectorizer"]["vocabulary_fit_scope"],
            "training rows only",
        )

    def test_label_identifiers_and_unknown_priority_are_not_features(self) -> None:
        result = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )
        self.assertFalse(
            any(
                name.startswith(
                    (
                        "tone::",
                        "tone_label::",
                        "priority::",
                        "article_id::",
                        "api_url::",
                    )
                )
                for name in result.feature_names
            )
        )
        self.assertIn("target_tone", result.manifest.columns)

    def test_reproducibility_and_persisted_dimensions(self) -> None:
        first = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )
        second = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )
        self.assertEqual(first.feature_names, second.feature_names)
        self.assertEqual((first.matrix != second.matrix).nnz, 0)
        pd.testing.assert_frame_equal(first.manifest, second.manifest)

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = save_feature_dataset(first, temp_dir)
            saved = load_npz(paths["matrix_path"])
            manifest = pd.read_csv(paths["manifest_path"])
            self.assertEqual(saved.shape, (len(manifest), len(first.feature_names)))
            self.assertEqual(saved.shape, first.matrix.shape)

    def test_input_and_leakage_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "article_id"):
            validate_feature_input(
                pd.concat([self.data, self.data.iloc[[0]]], ignore_index=True)
            )

        result = build_feature_dataset(
            self.data,
            min_document_frequency=2,
            max_features_per_field=100,
        )
        bad_names = result.feature_names + ["tone_label::leak"]
        bad_matrix = sparse.hstack(
            [result.matrix, sparse.csr_matrix((result.matrix.shape[0], 1))],
            format="csr",
        )
        with self.assertRaisesRegex(ValueError, "Forbidden or unapproved predictors"):
            validate_feature_artifacts(bad_matrix, result.manifest, bad_names)

        wrong_manifest = result.manifest.copy()
        wrong_manifest.loc[wrong_manifest["split"].eq("test").idxmax(), "split"] = "train"
        with self.assertRaisesRegex(ValueError, "chronological split rules"):
            validate_temporal_splits(wrong_manifest)


if __name__ == "__main__":
    unittest.main()
