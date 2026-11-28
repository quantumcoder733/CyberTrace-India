"""Focused tests for source-separated EDA and its interpretation safeguards."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.eda._common import multi_value_frequency
from src.eda.data_quality import profile_data_quality
from src.eda.ncrb_analysis import analyze_ncrb_sources
from src.eda.overview import build_dataset_overview
from src.eda.text_analysis import analyze_text
from src.eda.time_series import build_article_time_series
from src.eda.run_eda import PROJECT_ROOT, run_eda


class EdaTests(unittest.TestCase):
    def test_multi_value_counts_are_unique_per_article(self) -> None:
        data = pd.DataFrame(
            {
                "article_id": ["a1", "a2"],
                "themes": ["Phishing; phishing; Online Fraud", "phishing"],
            }
        )
        counts = multi_value_frequency(data, "themes").set_index("value")["article_count"]
        self.assertEqual(int(counts["phishing"]), 2)
        self.assertEqual(int(counts["online fraud"]), 1)

    def test_quality_profile_flags_without_mutating_or_filling(self) -> None:
        data = pd.DataFrame(
            {
                "article_id": ["a1", "a1", "a3"],
                "date": ["2024-01-01", "invalid", "2024-02-01"],
                "date_raw": ["2024-01-01", "invalid", "2024-02-01"],
                "month": ["2024-01", "2024-01", "2024-03"],
                "priority": [7, 9, None],
                "country": ["India", None, "India"],
            }
        )
        original = data.copy(deep=True)
        quality = profile_data_quality(
            data,
            dataset_name="test news",
            date_column="date",
            month_column="month",
            outlier_columns=["priority"],
        )
        self.assertEqual(quality["invalid_nonempty_dates"], 1)
        self.assertEqual(quality["date_month_mismatch_rows"], 1)
        self.assertEqual(quality["duplicate_id_rows_keep_all"], 2)
        self.assertEqual(quality["exact_duplicate_rows_keep_all"], 0)
        self.assertEqual(int(quality["missingness"].set_index("column").loc["country", "missing_count"]), 1)
        pd.testing.assert_frame_equal(data, original)

    def test_overview_labels_measurement_units_conservatively(self) -> None:
        article_data = pd.DataFrame(
            {
                "article_id": ["a1", "a2", "a3", "a4", "a5", "a6"],
                "date": ["2024-01-01"] * 6,
                "priority": [1, 2, 3, 4, 5, 6],
                "category": ["a", "b", "c", "d", "e", "f"],
            }
        )
        overview = build_dataset_overview(article_data, "news", "news_articles")
        self.assertEqual(overview["rows"], 6)
        self.assertIn("not a verified incident", overview["observation_unit"])
        self.assertEqual(
            next(
                item["measurement_scale"]
                for item in overview["columns_profile"]
                if item["column"] == "article_id"
            ),
            "identifier",
        )
        self.assertFalse(
            next(
                item["high_cardinality"]
                for item in overview["columns_profile"]
                if item["column"] == "priority"
            )
        )
        self.assertFalse(
            next(
                item["high_cardinality"]
                for item in overview["columns_profile"]
                if item["column"] == "category"
            )
        )

    def test_article_series_uses_record_ids_and_marks_complete_years(self) -> None:
        dates = pd.date_range("2020-01-01", "2021-12-01", freq="MS")
        data = pd.DataFrame(
            {
                "article_id": [f"a{index}" for index in range(len(dates))],
                "date": dates.strftime("%Y-%m-%d"),
            }
        )
        data.loc[len(data) - 1, "date"] = "2021-12-31"
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        result = build_article_time_series(data)
        monthly = result["monthly"]
        yearly = result["yearly"].set_index("year")
        self.assertEqual(int(monthly["unique_articles"].sum()), len(dates))
        self.assertTrue(bool(yearly.loc[2020, "complete_calendar_year"]))
        self.assertTrue(bool(yearly.loc[2021, "complete_calendar_year"]))
        self.assertIn("media-sample coverage", result["note"])

        partial = pd.DataFrame(
            {
                "article_id": ["p1", "p2"],
                "date": ["2022-01-01", "2022-02-14"],
            }
        )
        partial_result = build_article_time_series(partial)
        february = partial_result["monthly"].loc[
            partial_result["monthly"]["month"].eq(pd.Timestamp("2022-02-01"))
        ].iloc[0]
        self.assertFalse(bool(february["month_complete"]))
        self.assertTrue(pd.isna(february["year_over_year_change_pct"]))

    def test_text_analysis_discloses_missing_article_prose(self) -> None:
        data = pd.DataFrame(
            {
                "article_id": ["a1", "a2"],
                "themes": ["phishing prevention; phishing prevention", "phishing"],
                "keywords": ["email scam", None],
                "tone": ["negative", "neutral"],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            result = analyze_text(data, "fixture", temp_dir, temp_dir)
            themes = result["tag_frequencies"]["themes"].set_index("value")
            self.assertEqual(int(themes.loc["phishing prevention", "article_count"]), 1)
            self.assertFalse(result["title_keyword_analysis_available"])
            self.assertFalse(result["article_body_analysis_available"])
            self.assertTrue((Path(temp_dir) / "fixture_tag_word_frequency.csv").is_file())

    def test_ncrb_validation_and_end_to_end_artifacts(self) -> None:
        data_root = PROJECT_ROOT / "data"
        state = pd.read_csv(data_root / "official" / "ncrb_state_wise_2020_2024.csv")
        crime = pd.read_csv(data_root / "official" / "ncrb_crime_heads_2020_2024.csv")
        validation = analyze_ncrb_sources(state, crime)
        self.assertTrue(validation["all_checks_passed"])
        self.assertEqual(validation["jurisdiction_count"], 36)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result = run_eda(
                project_root=PROJECT_ROOT,
                output_dir=root / "reports" / "eda",
                figures_dir=root / "figures" / "eda",
            )
            self.assertEqual(result["dataset_count"], 21)
            self.assertTrue(result["report_path"].is_file())
            self.assertTrue((result["tables_dir"] / "dataset_overview.csv").is_file())
            self.assertTrue((result["tables_dir"] / "ncrb_table_reconciliation.csv").is_file())
            report = result["report_path"].read_text(encoding="utf-8")
            self.assertIn("not cybercrime incidence", report)
            self.assertIn("No article title or body/text column exists", report)
            self.assertTrue(any((root / "figures" / "eda").glob("*.png")))


if __name__ == "__main__":
    unittest.main()
