"""Focused tests for the non-destructive dataset preparation pipeline."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_cleaner import clean_dataset, run_cleaning_pipeline
from src.data_loader import load_dataset
from src.data_validator import (
    EXPECTED_COLUMNS,
    get_duplicate_counts,
    validate_column_consistency,
)


def make_dataset() -> pd.DataFrame:
    """Small synthetic fixture; values are test inputs, not project observations."""
    return pd.DataFrame(
        {
            "article_id": ["a1", "a2", "a2"],
            "date": ["2024-01-03", "not-a-date", "2024-01-03"],
            "month": ["2024-01", "2024-02", "2024-02"],
            "country": [" India ", None, " India "],
            "state": ["Maharashtra", None, "Maharashtra"],
            "city": ["Mumbai", None, "Mumbai"],
            "continent": ["Asia", None, "Asia"],
            "tone": ["Negative", "positive", "Negative"],
            "tone_label": ["Very_Neg", "slight_pos", "Very_Neg"],
            "priority": [8, None, 8],
            "themes": [" Phishing ;  Online Fraud ", None, " Phishing ;  Online Fraud "],
            "keywords": [None, None, None],
            "organisations": [None, None, None],
            "places": [None, None, None],
            "matched_terms": [" Cybercrime ", "online fraud", " Cybercrime "],
            "api_url": ["https://example.test/a1", "https://example.test/a2", "https://example.test/a2"],
        }
    )


class DataCleaningTests(unittest.TestCase):
    def test_dataset_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.csv"
            make_dataset().to_csv(path, index=False)
            loaded = load_dataset(path)
        self.assertEqual(loaded.shape, (3, 16))
        self.assertEqual(str(loaded["article_id"].dtype), "string")

    def test_missing_values_are_not_filled_with_zero(self) -> None:
        cleaned = clean_dataset(make_dataset())
        self.assertTrue(pd.isna(cleaned.loc[1, "country"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "priority"]))
        self.assertEqual(int(cleaned["country"].isna().sum()), 1)

    def test_date_parsing_and_components(self) -> None:
        cleaned = clean_dataset(make_dataset())
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(cleaned["date"].dtype))
        self.assertEqual(cleaned.loc[0, "date"].strftime("%Y-%m-%d"), "2024-01-03")
        self.assertEqual(int(cleaned.loc[0, "year"]), 2024)
        self.assertEqual(int(cleaned.loc[0, "month_num"]), 1)
        self.assertEqual(int(cleaned.loc[0, "day"]), 3)
        self.assertEqual(cleaned.loc[0, "weekday"], "Wednesday")
        self.assertTrue(bool(cleaned.loc[1, "date_parse_invalid"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "month_mismatch"]))
        self.assertTrue(bool(cleaned.loc[2, "month_mismatch"]))
        self.assertEqual(cleaned.loc[1, "date_raw"], "not-a-date")

    def test_duplicate_detection_does_not_remove_records(self) -> None:
        source = pd.concat([make_dataset().iloc[[0]], make_dataset().iloc[[0]]], ignore_index=True)
        cleaned = clean_dataset(source)
        counts = get_duplicate_counts(source)
        self.assertEqual(len(cleaned), len(source))
        self.assertEqual(counts["exact_duplicate_rows"], 2)
        self.assertEqual(counts["duplicate_article_id_rows"], 2)

    def test_column_consistency_and_transformations(self) -> None:
        source = make_dataset()
        cleaned = clean_dataset(source)
        schema = validate_column_consistency(source)
        self.assertEqual(schema["missing_expected"], [])
        self.assertEqual(schema["unexpected"], [])
        for column in EXPECTED_COLUMNS:
            self.assertIn(column, cleaned.columns)
        self.assertEqual(cleaned.loc[0, "country"], "india")
        self.assertEqual(cleaned.loc[0, "themes"], "phishing; online fraud")
        self.assertEqual(cleaned.loc[0, "matched_terms"], "cybercrime")
        self.assertEqual(int(cleaned["month_mismatch"].fillna(False).sum()), 1)

    def test_numeric_parsing_and_column_name_standardization(self) -> None:
        source = make_dataset().rename(columns={"article_id": " Article ID "})
        source["priority"] = ["9", "not-a-number", None]
        cleaned = clean_dataset(source)

        self.assertIn("article_id", cleaned.columns)
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned["priority"].dtype))
        self.assertEqual(float(cleaned.loc[0, "priority"]), 9.0)
        self.assertTrue(pd.isna(cleaned.loc[1, "priority"]))
        self.assertTrue(bool(cleaned.loc[1, "priority_parse_invalid"]))
        self.assertFalse(bool(cleaned.loc[2, "priority_parse_invalid"]))

    def test_pipeline_output_and_quality_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "input.csv"
            output = root / "processed" / "cleaned.csv"
            report = root / "reports" / "quality.md"
            make_dataset().to_csv(source, index=False)

            result = run_cleaning_pipeline(source, output, report)
            persisted = pd.read_csv(output, low_memory=False)

            self.assertEqual(result["original_rows"], 3)
            self.assertEqual(result["processed_rows"], 3)
            self.assertEqual(len(persisted), 3)
            self.assertTrue(output.is_file())
            self.assertTrue(report.is_file())
            content = report.read_text(encoding="utf-8")
            self.assertIn("Missing values by original column", content)
            self.assertIn("Supporting aggregate validation", content)
            self.assertIn("not verified incident records", content)

    def test_pipeline_rejects_missing_required_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "input.csv"
            output = root / "processed" / "cleaned.csv"
            report = root / "reports" / "quality.md"
            make_dataset().drop(columns="country").to_csv(source, index=False)

            with self.assertRaisesRegex(ValueError, "missing required columns"):
                run_cleaning_pipeline(source, output, report)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
