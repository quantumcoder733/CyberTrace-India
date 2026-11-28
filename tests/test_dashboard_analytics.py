"""Functional tests for the Dataset Explorer, Data Quality, and Crime Analysis pages."""

from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard.crime_service import (
    available_crime_heads,
    available_crime_years,
    crime_head_distribution,
    crime_head_trends,
    detail_total_completeness,
    national_year_metrics,
    state_case_change,
    state_case_ranking,
)
from src.dashboard.dataset_catalog import (
    DATASET_CATEGORIES,
    apply_dataset_filters,
    categorical_distribution,
    discover_csv_datasets,
    discover_non_csv_data_artifacts,
    load_csv_dataset,
    profile_dataset,
)
from src.dashboard.quality_service import (
    calculate_dataset_quality,
    quality_comparison_row,
)
from src.dashboard.data_service import load_ncrb_data
from src.dashboard.navigation import NAVIGATION_ITEMS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DatasetExplorerServiceTests(unittest.TestCase):
    def test_discovery_lists_source_and_eda_csv_datasets(self) -> None:
        catalog = discover_csv_datasets()
        by_path = {record.relative_path: record for record in catalog}
        self.assertIn("data/cybercrime-news-sample.csv", by_path)
        self.assertIn("data/official/ncrb_state_wise_2020_2024.csv", by_path)
        self.assertIn("reports/eda/tables/ncrb_all_india_trend.csv", by_path)
        self.assertEqual(
            by_path["data/official/ncrb_state_wise_2020_2024.csv"].category,
            "Official NCRB",
        )
        self.assertEqual(
            by_path["data/official/i4c_financial_fraud_aggregates.csv"].category,
            "I4C",
        )
        self.assertEqual(
            by_path["data/cybercrime-news-sample.csv"].category,
            "News coverage",
        )
        self.assertEqual(set(DATASET_CATEGORIES), {record.category for record in catalog})
        self.assertGreater(len(catalog), 22)
        artifacts = discover_non_csv_data_artifacts()
        self.assertIn("data/features/news_tone_features.npz", artifacts["artifact"].tolist())

    def test_dataset_load_profile_and_dynamic_filtering(self) -> None:
        path = "data/official/ncrb_state_wise_2020_2024.csv"
        data = load_csv_dataset(path)
        self.assertEqual(data.shape, (39, 10))
        profile = profile_dataset(data, path)
        self.assertEqual(profile["rows"], 39)
        self.assertEqual(profile["columns"], 10)
        self.assertIn("cases_2024", [item["column"] for item in profile["columns_profile"]])

        filtered = apply_dataset_filters(
            data,
            filter_column="cases_2024",
            numeric_bounds=(22_000, 30_000),
        )
        self.assertEqual(filtered["state_ut"].tolist(), ["Telangana"])
        state_filter = apply_dataset_filters(
            data,
            filter_column="state_ut",
            selected_values=("Assam", "Telangana"),
        )
        self.assertEqual(set(state_filter["state_ut"]), {"Assam", "Telangana"})
        searched = apply_dataset_filters(data, search_text="Telangana")
        self.assertIn("Telangana", searched["state_ut"].tolist())
        self.assertTrue(
            apply_dataset_filters(data, search_text="no matching record").empty
        )
        self.assertTrue(
            apply_dataset_filters(
                pd.DataFrame(columns=["state_ut"]),
                search_text="Telangana",
            ).empty
        )
        self.assertEqual(data.shape, (39, 10))

    def test_categorical_frequency_includes_missing_and_is_row_based(self) -> None:
        data = pd.DataFrame({"category": ["A", "A", "B", None]})
        distribution = categorical_distribution(data, "category")
        counts = distribution.set_index("value")["count"].to_dict()
        self.assertEqual(counts["A"], 2)
        self.assertEqual(counts["B"], 1)
        self.assertEqual(counts["(Missing)"], 1)
        self.assertAlmostEqual(float(distribution["share_pct"].sum()), 100.0)


class DataQualityServiceTests(unittest.TestCase):
    def test_missing_duplicates_date_and_month_checks_are_non_destructive(self) -> None:
        data = pd.DataFrame(
            {
                "region": ["X", "X", "Y"],
                "count": [1, 1, None],
                "date": ["2024-01-01", "2024-01-01", "not-a-date"],
                "month": ["2024-02", "2024-02", "2024-03"],
            }
        )
        original = data.copy(deep=True)
        quality = calculate_dataset_quality(data, "test-fixture")
        self.assertEqual(quality["missing_cells"], 1)
        self.assertEqual(quality["exact_duplicate_rows_keep_all"], 2)
        self.assertEqual(quality["exact_duplicate_rows_beyond_first"], 1)
        self.assertEqual(quality["invalid_nonempty_dates"], 1)
        self.assertEqual(quality["date_month_mismatch_rows"], 2)
        pd.testing.assert_frame_equal(data, original)

    def test_unavailable_checks_are_not_reported_as_zero(self) -> None:
        data = pd.DataFrame({"metric": [1, 2, 3]})
        quality = calculate_dataset_quality(data, "no-date-fixture")
        row = quality_comparison_row(
            "no-date-fixture",
            "Supporting analytical datasets",
            quality,
        )
        self.assertIsNone(row["invalid_nonempty_dates"])
        self.assertIsNone(row["date_month_mismatch_rows"])

    def test_empty_data_quality_profile_is_safe(self) -> None:
        empty = pd.DataFrame(columns=["date", "month", "value"])
        quality = calculate_dataset_quality(empty, "empty-fixture")
        self.assertEqual(quality["rows"], 0)
        self.assertEqual(quality["columns"], 3)
        self.assertEqual(quality["missing_cells"], 0)
        self.assertEqual(quality["exact_duplicate_rows_keep_all"], 0)
        self.assertEqual(len(quality["missingness"]), 3)


class CrimeAnalysisServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.state, cls.crime = load_ncrb_data()

    def test_year_metrics_use_published_national_totals(self) -> None:
        years = available_crime_years(self.state)
        self.assertEqual(years, [2020, 2021, 2022, 2023, 2024])
        metrics = national_year_metrics(self.state, self.crime, 2024)
        self.assertEqual(metrics["registered_cases"], 101_928)
        self.assertAlmostEqual(
            metrics["year_over_year_change_pct"],
            (101_928 - 86_420) / 86_420 * 100,
        )
        self.assertIsNone(national_year_metrics(self.state, self.crime, 2040)["registered_cases"])

    def test_state_and_year_filters_exclude_official_subtotals(self) -> None:
        all_states = state_case_ranking(self.state, 2024)
        self.assertEqual(len(all_states), 36)
        self.assertEqual(all_states.iloc[0]["state_ut"], "Telangana")
        selected = state_case_ranking(self.state, 2024, ["Assam", "Telangana"])
        self.assertEqual(set(selected["state_ut"]), {"Assam", "Telangana"})
        self.assertTrue(selected["region_type"].isin(["State", "Union Territory"]).all())
        self.assertTrue(state_case_ranking(self.state, 2040).empty)

    def test_state_change_uses_the_selected_years_and_guards_zero_baselines(self) -> None:
        changes = state_case_change(self.state, 2020, 2024, ["Assam", "Sikkim"])
        assam = changes.loc[changes["state_ut"].eq("Assam")].iloc[0]
        sikkim = changes.loc[changes["state_ut"].eq("Sikkim")].iloc[0]
        self.assertEqual(assam["change_cases"], -3_122)
        self.assertAlmostEqual(assam["change_pct"], -88.4419263456)
        self.assertTrue(pd.isna(sikkim["change_pct"]))
        self.assertTrue(
            state_case_change(self.state, 2040, 2041).empty
        )

    def test_crime_head_filters_preserve_missing_values_and_detail_only(self) -> None:
        heads = available_crime_heads(self.crime)
        self.assertEqual(len(heads), 31)
        fraud = crime_head_distribution(self.crime, 2024, ["Fraud"])
        self.assertEqual(fraud.iloc[0]["crime_head"], "Fraud")
        self.assertEqual(int(fraud.iloc[0]["registered_cases"]), 29_758)
        missing_head = crime_head_distribution(
            self.crime,
            2020,
            ["Breach of Confidentiality & Privacy"],
        )
        self.assertTrue(pd.isna(missing_head.iloc[0]["registered_cases"]))
        trends = crime_head_trends(
            self.crime,
            ["Breach of Confidentiality & Privacy"],
        )
        self.assertEqual(trends["year"].tolist(), [2024])
        self.assertTrue(
            crime_head_distribution(self.crime, 2040).empty
        )
        self.assertTrue(crime_head_trends(self.crime, []).empty)

    def test_detail_reconciliation_reports_unavailable_cells(self) -> None:
        complete = detail_total_completeness(self.state, self.crime, 2024)
        incomplete = detail_total_completeness(self.state, self.crime, 2020)
        self.assertTrue(complete["reconciles"])
        self.assertEqual(complete["available_detail_sum"], 101_928)
        self.assertFalse(incomplete["reconciles"])
        self.assertGreater(incomplete["missing_detail_rows"], 0)


class AnalyticalPageAppTests(unittest.TestCase):
    def test_three_analytical_pages_render_without_streamlit_exceptions(self) -> None:
        app_test = AppTest.from_file(
            str(PROJECT_ROOT / "app.py"),
            default_timeout=60,
        )
        app_test.run()
        for page in ("Dataset Explorer", "Data Quality", "Crime Analysis"):
            option = next(
                item for item in app_test.radio[0].options if item.endswith(page)
            )
            app_test.radio[0].set_value(option).run()
            self.assertEqual(
                len(app_test.exception),
                0,
                msg=f"{page} raised a Streamlit exception",
            )

    def test_all_current_navigation_entries_have_page_descriptions(self) -> None:
        from src.dashboard.config import PAGE_LABELS

        self.assertTrue(
            {"Dataset Explorer", "Data Quality", "Crime Analysis"}.issubset(PAGE_LABELS)
        )
        self.assertEqual(
            {item.name for item in NAVIGATION_ITEMS},
            set(PAGE_LABELS),
        )


if __name__ == "__main__":
    unittest.main()
