"""Integration tests for the real-data ML readiness assessment."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.features.feature_builder import DEFAULT_INPUT_PATH
from src.features.ml_readiness import run_ml_readiness


class MlReadinessTests(unittest.TestCase):
    def test_assessment_and_feature_artifacts_use_real_project_data(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result = run_ml_readiness(
                input_path=DEFAULT_INPUT_PATH,
                output_dir=root / "features",
                report_path=root / "ml_readiness_report.md",
            )

            report = result["report_path"].read_text(encoding="utf-8")
            manifest = pd.read_csv(result["feature_paths"]["manifest_path"])
            self.assertIn("weak-label", report)
            self.assertIn("not sentiment analysis", report)
            self.assertIn("2025 through the available partial 2026 period", report)
            self.assertIn("financial fraud detection", report)
            self.assertIn("20/20 passing arithmetic checks", report)
            self.assertIn("contains **21 CSV files**", report)
            self.assertEqual(len(manifest), 24534)
            self.assertFalse(result["dataset"].metadata["model_training_performed"])
            self.assertTrue(result["feature_paths"]["matrix_path"].is_file())
            self.assertTrue(result["feature_paths"]["metadata_path"].is_file())


if __name__ == "__main__":
    unittest.main()
