"""Tests for source-specific dashboard figures and page wiring."""

from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard.config import PAGE_LABELS
from src.dashboard.data_service import (
    calculate_overview_metrics,
    get_i4c_measure,
    get_news_monthly_coverage,
    get_ncrb_all_india_trend,
    get_ncrb_crime_head_comparison,
    get_ncrb_jurisdiction_comparison,
    load_i4c_data,
    load_news_data,
    load_ncrb_data,
)
from src.dashboard.navigation import NAVIGATION_ITEMS
from src.dashboard.financial_service import format_i4c_value


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DashboardDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.news = load_news_data()
        cls.state, cls.crime = load_ncrb_data()
        cls.i4c = load_i4c_data()
        cls.metrics = calculate_overview_metrics(cls.news, cls.state)

    def test_latest_all_india_metric_and_yoy_are_source_derived(self) -> None:
        self.assertEqual(self.metrics.ncrb_latest_year, 2024)
        self.assertEqual(self.metrics.ncrb_latest_cases, 101_928)
        self.assertEqual(self.metrics.ncrb_previous_year, 2023)
        self.assertEqual(self.metrics.ncrb_previous_cases, 86_420)
        self.assertAlmostEqual(
            self.metrics.ncrb_yoy_change_pct,
            (101_928 - 86_420) / 86_420 * 100,
        )
        self.assertEqual(self.metrics.ncrb_jurisdiction_count, 36)

    def test_news_statistics_match_original_article_metadata(self) -> None:
        dates = pd.to_datetime(self.news["date"], format="mixed", errors="coerce").dropna()
        self.assertEqual(
            self.metrics.news_article_count,
            int(self.news["article_id"].nunique()),
        )
        self.assertEqual(self.metrics.news_date_min, dates.min())
        self.assertEqual(self.metrics.news_date_max, dates.max())
        monthly = get_news_monthly_coverage(self.news)
        self.assertFalse(monthly.empty)
        self.assertTrue({"month", "unique_articles"}.issubset(monthly.columns))

    def test_ncrb_charts_exclude_published_subtotals_and_totals(self) -> None:
        trend = get_ncrb_all_india_trend(self.state)
        self.assertEqual(trend["year"].tolist(), [2020, 2021, 2022, 2023, 2024])
        self.assertEqual(int(trend.iloc[-1]["registered_cases"]), 101_928)

        jurisdictions = get_ncrb_jurisdiction_comparison(self.state, 2024, limit=10)
        self.assertEqual(len(jurisdictions), 10)
        self.assertTrue(jurisdictions["region_type"].isin(["State", "Union Territory"]).all())
        self.assertTrue(jurisdictions["registered_cases"].is_monotonic_decreasing)

        crime_heads = get_ncrb_crime_head_comparison(self.crime, 2024, limit=10)
        self.assertEqual(len(crime_heads), 10)
        self.assertTrue(crime_heads["record_type"].eq("Crime head").all())
        self.assertIn("Fraud", crime_heads["crime_head"].tolist())

    def test_i4c_qualifiers_periods_units_and_categories_are_preserved(self) -> None:
        expected_values = {
            "financial_fraud_complaints": "More than 6,589,201 complaints",
            "reported_financial_amount": "More than ₹55,050 crore",
            "amount_marked_as_lien": "More than ₹8,189 crore",
            "fir_registered": "More than 195,760 FIRs",
            "complaints_covered_by_amount_saved_statement": (
                "More than 32.80 lakh complaints"
            ),
            "financial_amount_saved": "More than ₹11,158 crore",
        }
        for measure, expected_value in expected_values.items():
            with self.subTest(measure=measure):
                row = get_i4c_measure(self.i4c, measure)
                self.assertIsNotNone(row)
                assert row is not None
                value, context = format_i4c_value(row)
                self.assertEqual(value, expected_value)
                self.assertIn(str(row["source_system"]), context)
                if pd.notna(row["period_start_year"]):
                    self.assertIn("2021–2025 aggregate; not annual", context)
                else:
                    self.assertIn("As of 30 Jun 2026", context)

    def test_every_requested_navigation_destination_is_present(self) -> None:
        self.assertEqual(
            {item.name for item in NAVIGATION_ITEMS},
            set(PAGE_LABELS),
        )

    def test_streamlit_app_loads_overview_without_exceptions(self) -> None:
        app_test = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        app_test.run()
        self.assertEqual(len(app_test.exception), 0)
        self.assertEqual(len(app_test.radio[0].options), len(NAVIGATION_ITEMS))
        self.assertTrue(any("Overview" in option for option in app_test.radio[0].options))


if __name__ == "__main__":
    unittest.main()
