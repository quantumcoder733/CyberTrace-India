"""Tests for Advanced EDA services and the saved ML experiment dashboard."""

from datetime import date
from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard.dataset_catalog import discover_csv_datasets, load_csv_dataset
from src.dashboard.eda_service import (
    aggregate_time_series,
    categorical_crosstab,
    categorical_summary,
    correlation_matrix,
    date_columns,
    discretize_numeric_column,
    duplicate_summary,
    iqr_outlier_review,
    missingness_summary,
    numeric_columns,
    numeric_pair_sample,
    numeric_pivot_table,
    numerical_summary,
    replacement_frequency_comparison,
)
from src.dashboard.ml_service import (
    classification_report_table,
    confusion_matrix_table,
    extract_test_metrics,
    load_ml_experiment_artifacts,
    load_tone_prediction_pipeline,
    model_comparison_table,
    partition_summary,
    predict_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AdvancedEdaServiceTests(unittest.TestCase):
    def test_dataset_catalog_and_dynamic_type_selection(self) -> None:
        catalog = discover_csv_datasets()
        self.assertIn(
            "data/processed/cybercrime_cleaned.csv",
            {record.relative_path for record in catalog},
        )
        data = load_csv_dataset("data/processed/cybercrime_cleaned.csv")
        self.assertTrue(numeric_columns(data))
        self.assertFalse(categorical_summary(data, "tone").empty)
        self.assertIn("date", date_columns(data))

    def test_statistics_correlation_and_bounded_pairs_use_selected_columns(self) -> None:
        data = pd.DataFrame(
            {
                "first": [1, 2, 3, 4],
                "second": [2, 4, 6, 8],
                "label": ["A", "A", "B", "B"],
            }
        )
        summary = numerical_summary(data, ["first"])
        self.assertEqual(summary.iloc[0]["mean"], 2.5)
        self.assertEqual(summary.iloc[0]["median"], 2.5)
        matrix = correlation_matrix(data, ["first", "second"])
        self.assertAlmostEqual(float(matrix.loc["first", "second"]), 1.0)
        pairs = numeric_pair_sample(data, "first", "second", limit=2)
        self.assertEqual(len(pairs), 2)
        counts, shares = categorical_crosstab(data, "label", "label")
        self.assertTrue(counts.empty)
        self.assertTrue(shares.empty)
        counts, shares = categorical_crosstab(
            pd.DataFrame({"left": ["A", "A", "B"], "right": ["X", "Y", "X"]}),
            "left",
            "right",
        )
        self.assertEqual(int(counts.to_numpy().sum()), 3)
        self.assertTrue((shares.sum(axis=1).sub(1).abs() < 1e-12).all())
        pivot = numeric_pivot_table(
            pd.DataFrame(
                {
                    "row": ["A", "A", "B"],
                    "column": ["X", "Y", "X"],
                    "value": [1, 3, 5],
                }
            ),
            "row",
            "column",
            "value",
            aggregation="mean",
        )
        self.assertEqual(float(pivot.loc["A", "X"]), 1.0)

    def test_iqr_missing_duplicates_and_temporary_transformations(self) -> None:
        data = pd.DataFrame(
            {
                "amount": [1, 2, 2, 3, 100],
                "category": ["A", "A", "B", "B", "B"],
                "optional": [None, 1, None, 2, 3],
            }
        )
        original = data.copy(deep=True)
        summary, outliers = iqr_outlier_review(data, "amount")
        self.assertIsNotNone(summary)
        self.assertEqual(summary["outlier_count"], 1)
        self.assertEqual(outliers["amount"].tolist(), [100])
        missing = missingness_summary(data).set_index("column")
        self.assertEqual(int(missing.loc["optional", "missing_count"]), 2)
        duplicates = duplicate_summary(pd.DataFrame({"x": [1, 1, 2]}))
        self.assertEqual(duplicates["duplicate_rows_keep_all"], 2)
        self.assertEqual(duplicates["duplicate_rows_beyond_first"], 1)
        binned = discretize_numeric_column(data, "amount", bins=3)
        self.assertEqual(int(binned["count"].sum()), 5)
        comparison = replacement_frequency_comparison(
            data,
            "category",
            "A",
            "Other",
        ).set_index("value")
        self.assertEqual(int(comparison.loc["Other", "after_count"]), 2)
        pd.testing.assert_frame_equal(data, original)

    def test_monthly_and_yearly_date_filtering_and_empty_data(self) -> None:
        data = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-02-03", "2025-01-03", "invalid", None],
                "value": [1, 2, 3, 4, 5],
            }
        )
        monthly, invalid = aggregate_time_series(
            data,
            "date",
            frequency="month",
            start_date=date(2024, 1, 1),
            end_date=date(2024, 2, 28),
            numeric_column="value",
            aggregation="sum",
        )
        self.assertEqual(monthly["period"].tolist(), ["2024-01", "2024-02"])
        self.assertEqual(monthly["record_count"].tolist(), [1, 1])
        self.assertEqual(monthly["sum_value"].tolist(), [1, 2])
        self.assertEqual(invalid, 1)
        yearly, _ = aggregate_time_series(data, "date", frequency="year")
        self.assertEqual(yearly["period"].tolist(), ["2024", "2025"])
        empty, _ = aggregate_time_series(
            data.iloc[0:0],
            "date",
            frequency="year",
        )
        self.assertTrue(empty.empty)


class MachineLearningDashboardServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.artifacts = load_ml_experiment_artifacts()

    def test_saved_artifacts_comparison_metrics_and_partition_counts(self) -> None:
        comparison = model_comparison_table(self.artifacts["comparison"])
        self.assertEqual(len(comparison), 4)
        self.assertTrue(comparison["selected_for_test"].any())
        self.assertIn(
            "LinearSVC",
            comparison.loc[comparison["selected_for_test"], "model"].tolist(),
        )
        metrics = extract_test_metrics(self.artifacts["test_metrics"])
        self.assertAlmostEqual(metrics["selected"]["accuracy"], 0.7772175108870043)
        self.assertFalse(metrics["test_partition_used_for_selection"])
        report = classification_report_table(self.artifacts["test_metrics"])
        self.assertIn("neutral", report["class_or_average"].tolist())
        matrix = confusion_matrix_table(self.artifacts["test_metrics"])
        self.assertEqual(matrix.shape, (3, 3))
        partitions = partition_summary(self.artifacts["manifest"])
        self.assertEqual(
            partitions.set_index("split")["rows"].to_dict(),
            {"Train": 11165, "Validation": 4643, "Test": 8726},
        )

    def test_coefficient_artifacts_and_saved_prediction_pipeline(self) -> None:
        coefficients = self.artifacts["coefficients"]
        rankings = self.artifacts["coefficient_rankings"]
        self.assertGreater(len(coefficients), 0)
        self.assertGreater(len(rankings), 0)
        self.assertIn("neutral", set(rankings["class"]))

        pipeline = load_tone_prediction_pipeline()
        prediction = predict_metadata(
            pipeline,
            date(2025, 1, 15),
            themes="phishing; online fraud",
            keywords="account safety",
        )
        self.assertIn(prediction["predicted_source_tone"], {"negative", "neutral", "positive"})
        self.assertFalse(prediction["decision_scores_are_probabilities"])
        self.assertEqual(set(prediction["decision_scores"]), {"negative", "neutral", "positive"})
        with self.assertRaises(ValueError):
            predict_metadata(pipeline, "not-a-date", themes="phishing")

    def test_empty_ml_artifact_summaries_are_safe(self) -> None:
        self.assertTrue(model_comparison_table(pd.DataFrame()).empty)
        self.assertTrue(
            classification_report_table(
                {
                    "selected_model_test_metrics": {},
                    "majority_baseline_test_metrics": {},
                }
            ).empty
        )


class AdvancedEdaMlPageAppTests(unittest.TestCase):
    def test_advanced_eda_and_machine_learning_pages_render(self) -> None:
        app_test = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
        app_test.run()
        self.assertEqual(len(app_test.exception), 0)
        for page in ("Advanced EDA", "Machine Learning"):
            navigation = next(
                radio
                for radio in app_test.radio
                if any(str(option).endswith("Overview") for option in radio.options)
            )
            option = next(
                item for item in navigation.options if str(item).endswith(page)
            )
            navigation.set_value(option).run()
            self.assertEqual(
                len(app_test.exception),
                0,
                msg=f"{page} raised a Streamlit exception",
            )


if __name__ == "__main__":
    unittest.main()
