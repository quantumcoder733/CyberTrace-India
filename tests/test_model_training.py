"""Synthetic, deterministic tests for chronological tone-model training."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.features.feature_builder import FeatureDataset
from src.features.feature_validation import validate_feature_artifacts
from src.models.prediction import predict_from_feature_dataset
from src.models.run_experiment import run_experiment
from src.models.trainer import run_training_study


def _synthetic_features() -> FeatureDataset:
    labels = ("negative", "neutral", "positive")
    feature_names = [
        "themes::negative_signal",
        "themes::neutral_signal",
        "themes::positive_signal",
        "calendar__year_standardized",
        "tag_missing__themes",
    ]
    rows = []
    records = []
    row_index = 0
    for split, year, repetitions in (
        ("train", 2021, 3),
        ("validation", 2024, 2),
        ("test", 2025, 2),
    ):
        for label_index, label in enumerate(labels):
            for repetition in range(repetitions):
                row = [0.0] * len(feature_names)
                row[label_index] = 1.0
                row[3] = float(year - 2021)
                row[4] = float(repetition == 0)
                rows.append(row)
                records.append(
                    {
                        "article_id": f"article-{row_index:03}",
                        "publication_date": f"{year}-01-{row_index % 28 + 1:02}",
                        "target_tone": label,
                        "split": split,
                    }
                )
                row_index += 1
    manifest = pd.DataFrame.from_records(records)
    class_counts = {
        split: {
            "rows": int(manifest["split"].eq(split).sum()),
            "class_counts": {
                label: int(
                    (
                        manifest["split"].eq(split)
                        & manifest["target_tone"].eq(label)
                    ).sum()
                )
                for label in labels
            },
        }
        for split in ("train", "validation", "test")
    }
    metadata = {
        "split_counts": class_counts,
        "tag_vectorizer": {"ngram_range": [1, 2]},
        "tag_vocabulary_sizes": {"themes": 3},
        "calendar_scaling": {
            "year_mean_fit_on_training_rows": 2021.0,
            "year_standard_deviation_fit_on_training_rows": 1.0,
        },
    }
    return FeatureDataset(
        matrix=sparse.csr_matrix(np.asarray(rows, dtype=np.float32)),
        manifest=manifest,
        feature_names=feature_names,
        metadata=metadata,
    )


class ModelTrainingTests(unittest.TestCase):
    def test_training_uses_fixed_chronological_splits_and_baseline(self) -> None:
        features = _synthetic_features()

        study = run_training_study(
            features,
            logistic_c_values=(1.0,),
            linear_svc_c_values=(1.0,),
            naive_bayes_alphas=(1.0,),
        )

        self.assertEqual(study.baseline.algorithm, "dummy_most_frequent")
        self.assertEqual(len(study.test_actual), 6)
        self.assertEqual(len(study.comparison), 4)
        self.assertIn(study.selected.algorithm, study.best_by_algorithm)
        self.assertEqual(study.selected_test_metrics["per_class"]["neutral"]["support"], 2)

    def test_test_labels_do_not_change_validation_model_selection(self) -> None:
        features = _synthetic_features()
        first = run_training_study(
            features,
            logistic_c_values=(1.0,),
            linear_svc_c_values=(1.0,),
            naive_bayes_alphas=(1.0,),
        )
        altered_manifest = features.manifest.copy()
        test_rows = altered_manifest["split"].eq("test")
        altered_manifest.loc[test_rows, "target_tone"] = np.roll(
            altered_manifest.loc[test_rows, "target_tone"].to_numpy(),
            1,
        )
        altered = FeatureDataset(
            features.matrix,
            altered_manifest,
            features.feature_names,
            features.metadata,
        )
        second = run_training_study(
            altered,
            logistic_c_values=(1.0,),
            linear_svc_c_values=(1.0,),
            naive_bayes_alphas=(1.0,),
        )

        self.assertEqual(first.selected.algorithm, second.selected.algorithm)
        self.assertEqual(first.selected.parameters, second.selected.parameters)
        self.assertEqual(
            first.selected.validation_metrics,
            second.selected.validation_metrics,
        )

    def test_feature_validation_rejects_target_proxy_columns(self) -> None:
        features = _synthetic_features()
        with self.assertRaisesRegex(ValueError, "Forbidden or unapproved predictors"):
            validate_feature_artifacts(
                sparse.hstack(
                    [
                        features.matrix,
                        sparse.csr_matrix((features.matrix.shape[0], 1)),
                    ],
                    format="csr",
                ),
                features.manifest,
                features.feature_names + ["tone_label"],
            )

    def test_experiment_saves_replayable_model_reports_and_visualizations(self) -> None:
        features = _synthetic_features()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            feature_dir = root / "features"
            feature_dir.mkdir()
            sparse.save_npz(feature_dir / "news_tone_features.npz", features.matrix)
            features.manifest.to_csv(feature_dir / "news_tone_manifest.csv", index=False)
            (feature_dir / "news_tone_feature_metadata.json").write_text(
                json.dumps(
                    {
                        **features.metadata,
                        "feature_names": features.feature_names,
                    }
                ),
                encoding="utf-8",
            )

            result = run_experiment(
                feature_dir=feature_dir,
                model_dir=root / "trained",
                report_dir=root / "reports" / "models",
                report_path=root / "reports" / "model_evaluation_report.md",
                visualization_dir=root / "visualizations" / "models",
            )
            replayed = predict_from_feature_dataset(result["model_path"], features)
            report = result["report_path"].read_text(encoding="utf-8")

            self.assertTrue(result["model_path"].is_file())
            self.assertTrue(result["model_metadata_path"].is_file())
            self.assertTrue(result["comparison_path"].is_file())
            self.assertTrue(result["test_predictions_path"].is_file())
            self.assertTrue((root / "reports" / "models" / "final_test_metrics.json").is_file())
            self.assertEqual(len(replayed), len(features.manifest))
            self.assertIn("not validated sentiment analysis", report)
            self.assertIn("Final test results", report)
            self.assertTrue(
                (root / "visualizations" / "models" / "test_confusion_selected.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
