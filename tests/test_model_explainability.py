"""Tests for persisted preprocessing, raw inference, and model explanations."""

import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.features.feature_builder import DEFAULT_INPUT_PATH, PROJECT_ROOT
from src.models.explainability import build_coefficient_tables
from src.models.prediction_pipeline import (
    DEFAULT_MODEL_PATH,
    TonePredictionPipeline,
    prepare_prediction_bundle,
)


class ModelExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.pipeline_path = Path(cls.temporary_directory.name) / "pipeline.joblib"
        cls.preparation = prepare_prediction_bundle(output_path=cls.pipeline_path)
        cls.pipeline = TonePredictionPipeline.load(cls.pipeline_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary_directory.cleanup()

    def test_preprocessor_rebuild_is_training_only_and_exact(self) -> None:
        self.assertEqual(self.preparation["maximum_matrix_difference"], 0.0)
        bundle = joblib.load(self.pipeline_path)
        self.assertIn("training rows through 2023", bundle["preprocessor"]["fit_scope"])
        self.assertEqual(
            bundle["estimator"].get_params(deep=False)["C"],
            joblib.load(DEFAULT_MODEL_PATH)["estimator"].get_params(deep=False)["C"],
        )

    def test_loaded_pipeline_reproduces_a_real_held_out_record(self) -> None:
        expected = pd.read_csv(
            PROJECT_ROOT / "data" / "features" / "news_tone_manifest.csv",
            dtype={"article_id": "string"},
        )
        test_id = expected.loc[expected["split"].eq("test"), "article_id"].iloc[0]
        predictions = pd.read_csv(
            PROJECT_ROOT / "reports" / "models" / "final_test_predictions.csv",
            dtype={"article_id": "string"},
        )
        raw_data = pd.read_csv(
            DEFAULT_INPUT_PATH,
            dtype={"article_id": "string"},
            low_memory=False,
        )
        record = raw_data.loc[raw_data["article_id"].eq(test_id)].iloc[0]
        result = self.pipeline.predict(
            {
                "article_id": record["article_id"],
                "date": record["date"],
                "themes": record["themes"],
                "keywords": record["keywords"],
                "matched_terms": record["matched_terms"],
            }
        )[0]
        expected_prediction = predictions.loc[
            predictions["article_id"].eq(test_id), "predicted_tone"
        ].iloc[0]
        self.assertEqual(result["predicted_source_tone"], expected_prediction)
        self.assertEqual(result["article_id"], test_id)

    def test_raw_pipeline_reproduces_all_saved_test_predictions(self) -> None:
        manifest = pd.read_csv(
            PROJECT_ROOT / "data" / "features" / "news_tone_manifest.csv",
            dtype={"article_id": "string"},
        )
        test_ids = manifest.loc[manifest["split"].eq("test"), "article_id"].astype(
            "string"
        )
        predictions = pd.read_csv(
            PROJECT_ROOT / "reports" / "models" / "final_test_predictions.csv",
            dtype={"article_id": "string"},
        )
        raw_data = pd.read_csv(
            DEFAULT_INPUT_PATH,
            dtype={"article_id": "string"},
            low_memory=False,
        ).set_index("article_id")
        self.assertTrue(raw_data.index.is_unique)
        raw_test = raw_data.loc[
            test_ids.tolist(),
            ["date", "themes", "keywords", "matched_terms"],
        ].reset_index()
        observed = [
            row["predicted_source_tone"]
            for row in self.pipeline.predict(raw_test, top_features=0)
        ]
        self.assertEqual(
            observed,
            predictions["predicted_tone"].astype(str).tolist(),
        )

    def test_missing_optional_tag_fields_are_handled_with_saved_indicators(self) -> None:
        normalized, matrix = self.pipeline.transform({"date": "2025-01-15"})
        self.assertEqual(len(normalized), 1)
        self.assertEqual(matrix.shape[1], len(self.pipeline.feature_names))
        for column in ("themes", "keywords", "matched_terms"):
            index = self.pipeline.feature_names.index(f"tag_missing__{column}")
            self.assertEqual(float(matrix[0, index]), 1.0)

    def test_invalid_or_leaking_inputs_are_rejected(self) -> None:
        invalid_inputs = (
            ({}, "requires a valid 'date'"),
            ({"date": "not-a-date"}, "invalid date"),
            ({"date": "2025-01-01", "tone": "negative"}, "target or selection fields"),
            ({"date": "2025-01-01", "tone_label": "negative"}, "target or selection fields"),
            ({"date": "2025-01-01", "priority": "high"}, "target or selection fields"),
            ({"date": "2025-01-01", "unknown": "value"}, "Unsupported"),
            ({"date": "2025-01-01", "themes": ["not", "a", "tag string"]}, "must contain strings"),
        )
        for record, message in invalid_inputs:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, message):
                    self.pipeline.predict(record)

    def test_decision_scores_and_local_explanations_are_not_probabilities(self) -> None:
        result = self.pipeline.predict(
            {
                "date": "2025-01-15",
                "themes": "phishing; online banking",
                "keywords": None,
                "matched_terms": "phishing",
            }
        )[0]
        self.assertEqual(set(result["decision_scores"]), {"negative", "neutral", "positive"})
        self.assertFalse(result["decision_scores_are_probabilities"])
        self.assertIn("not probabilities", result["confidence_caveat"])
        self.assertIn("not validated sentiment analysis", result["model_limitation"])
        self.assertLessEqual(len(result["supporting_features"]), 5)
        self.assertLessEqual(len(result["opposing_features"]), 5)
        _, matrix = self.pipeline.transform(
            {
                "date": "2025-01-15",
                "themes": "phishing; online banking",
                "keywords": None,
                "matched_terms": "phishing",
            }
        )
        predicted_index = ("negative", "neutral", "positive").index(
            result["predicted_source_tone"]
        )
        manual_score = (
            matrix @ self.pipeline.estimator.coef_[predicted_index]
            + self.pipeline.estimator.intercept_[predicted_index]
        )[0]
        self.assertAlmostEqual(
            result["decision_scores"][result["predicted_source_tone"]],
            float(manual_score),
        )

    def test_coefficients_are_ranked_per_class_and_feature(self) -> None:
        bundle = joblib.load(self.pipeline_path)
        all_coefficients, rankings = build_coefficient_tables(
            bundle["estimator"],
            self.pipeline.feature_names,
            top_n=5,
        )
        self.assertEqual(len(all_coefficients), 3 * len(self.pipeline.feature_names))
        self.assertEqual(set(rankings["class"]), {"negative", "neutral", "positive"})
        self.assertLessEqual(rankings.groupby(["class", "direction"]).size().max(), 5)
        self.assertTrue(all(rankings["coefficient"].notna()))

    def test_predict_rejects_reordered_saved_features(self) -> None:
        bundle = joblib.load(self.pipeline_path)
        bundle["preprocessor"]["feature_names"] = list(
            reversed(bundle["preprocessor"]["feature_names"])
        )
        bad_path = Path(self.temporary_directory.name) / "bad-order.joblib"
        joblib.dump(bundle, bad_path)
        with self.assertRaisesRegex(ValueError, "feature orders do not match"):
            TonePredictionPipeline.load(bad_path)


if __name__ == "__main__":
    unittest.main()
