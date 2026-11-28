"""Tests for I4C financial statements and news-coverage dashboard services."""

from datetime import date
from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard.data_service import load_i4c_data
from src.dashboard.financial_service import (
    I4C_MEASURE_ORDER,
    extract_i4c_metrics,
    format_i4c_value,
    numeric_i4c_value,
)
from src.dashboard.navigation import NAVIGATION_ITEMS
from src.dashboard.news_service import (
    GEOGRAPHY_SUPPORT_DATASETS,
    TAG_SUPPORT_DATASETS,
    article_time_series,
    filter_news_articles,
    load_geography_support_dataset,
    load_processed_news_data,
    load_tag_support_dataset,
    news_overview,
    theme_frequency,
    tone_by_year,
    tone_distribution,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FinancialFraudServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = load_i4c_data()
        cls.statements = extract_i4c_metrics(cls.source)

    def test_extracts_only_source_available_i4c_measures_in_defined_order(self) -> None:
        self.assertEqual(self.statements["measure"].tolist(), list(I4C_MEASURE_ORDER))
        self.assertEqual(len(self.statements), 6)
        self.assertEqual(
            self.statements["source_system"].tolist()[:4],
            [self.source.iloc[0]["source_system"]] * 4,
        )

    def test_missing_values_remain_unavailable_and_do_not_become_zero(self) -> None:
        data = self.source.copy()
        data.loc[
            data["measure"].eq("financial_amount_saved"),
            "value",
        ] = pd.NA
        statement = extract_i4c_metrics(data)
        saved = statement.loc[
            statement["measure"].eq("financial_amount_saved")
        ].iloc[0]
        self.assertEqual(format_i4c_value(saved)[0], "Unavailable")
        self.assertIsNone(numeric_i4c_value(statement, "financial_amount_saved"))
        self.assertTrue(extract_i4c_metrics(pd.DataFrame()).empty)

        optional_fields = saved.copy()
        optional_fields["value"] = "1.25"
        for field in ("qualifier", "currency", "value_unit"):
            optional_fields[field] = pd.NA
        self.assertEqual(format_i4c_value(optional_fields)[0], "1.25")

    def test_financial_formatting_preserves_qualifier_precision_period_and_unit(self) -> None:
        saved = self.statements.loc[
            self.statements["measure"].eq(
                "complaints_covered_by_amount_saved_statement"
            )
        ].iloc[0]
        value, context = format_i4c_value(saved)
        self.assertEqual(value, "More than 32.80 lakh complaints")
        self.assertIn("As of 30 Jun 2026", context)
        self.assertIn("CFCFRMS", context)

        reported = self.statements.loc[
            self.statements["measure"].eq("reported_financial_amount")
        ].iloc[0]
        value, context = format_i4c_value(reported)
        self.assertEqual(value, "More than ₹55,050 crore")
        self.assertIn("2021–2025 aggregate; not annual", context)

    def test_news_and_i4c_measures_remain_separate_sources(self) -> None:
        news = load_processed_news_data()
        self.assertEqual(news_overview(news)["article_count"], 24_600)
        self.assertNotIn("measure", news.columns)
        self.assertNotIn("article_count", self.statements.columns)
        self.assertEqual(
            numeric_i4c_value(self.statements, "financial_fraud_complaints"),
            6_589_201.0,
        )


class NewsCoverageServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_processed_news_data()

    def test_date_and_year_filters_select_only_requested_article_dates(self) -> None:
        filtered = filter_news_articles(
            self.data,
            start_date=date(2024, 1, 1),
            end_date=date(2024, 12, 31),
            years=[2024],
        )
        self.assertFalse(filtered.empty)
        self.assertTrue(pd.to_datetime(filtered["date"]).dt.year.eq(2024).all())
        self.assertEqual(len(filtered), 4_655)

    def test_theme_filter_matches_delimited_tags_and_does_not_mutate_source(self) -> None:
        theme = theme_frequency(self.data).iloc[0]["value"]
        original = self.data.copy(deep=True)
        filtered = filter_news_articles(self.data, themes=[theme])
        self.assertFalse(filtered.empty)
        self.assertTrue(
            filtered["themes"].str.casefold().str.contains(theme.casefold(), regex=False).all()
        )
        pd.testing.assert_frame_equal(self.data, original)

    def test_tone_distribution_and_year_shares_use_source_supplied_labels(self) -> None:
        distribution = tone_distribution(self.data).set_index("value")["article_count"]
        self.assertEqual(int(distribution["negative"]), 19_861)
        self.assertEqual(int(distribution["neutral"]), 119)
        self.assertEqual(int(distribution["positive"]), 4_554)
        yearly = tone_by_year(self.data)
        totals = yearly.groupby("year")["share_pct"].sum()
        self.assertTrue((totals.sub(100).abs() < 1e-9).all())

    def test_geography_support_tables_load_independently(self) -> None:
        self.assertEqual(
            set(GEOGRAPHY_SUPPORT_DATASETS),
            {"Countries", "Indian states", "US states", "Cities", "Continents"},
        )
        for name, (_, label_column) in GEOGRAPHY_SUPPORT_DATASETS.items():
            with self.subTest(dataset=name):
                support = load_geography_support_dataset(name)
                self.assertIn(label_column, support.columns)
                self.assertIn("articles_2023_2026", support.columns)
        with self.assertRaises(ValueError):
            load_geography_support_dataset("NCRB States")

    def test_theme_and_organisation_support_tables_load_independently(self) -> None:
        for name, (_, label_column) in TAG_SUPPORT_DATASETS.items():
            with self.subTest(dataset=name):
                support = load_tag_support_dataset(name)
                self.assertIn(label_column, support.columns)
                self.assertIn("articles_2023_2026", support.columns)

    def test_empty_news_input_has_stable_empty_summaries_and_filters(self) -> None:
        empty = pd.DataFrame(
            columns=["article_id", "date", "themes", "country", "tone"]
        )
        self.assertTrue(
            filter_news_articles(
                empty,
                start_date=date(2024, 1, 1),
                themes=["fraud"],
                search_text="unknown",
            ).empty
        )
        overview = news_overview(empty)
        self.assertEqual(overview["article_count"], 0)
        self.assertIsNone(overview["date_min"])
        self.assertEqual(overview["unique_themes"], 0)
        series = article_time_series(empty)
        self.assertTrue(series["monthly"].empty)
        self.assertTrue(series["yearly"].empty)


class FinancialNewsPageAppTests(unittest.TestCase):
    def test_financial_and_news_pages_render_without_streamlit_exceptions(self) -> None:
        app_test = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        app_test.run()
        self.assertEqual(len(app_test.exception), 0)
        for page in ("Financial Fraud", "News Coverage"):
            option = next(
                item for item in app_test.radio[0].options if item.endswith(page)
            )
            app_test.radio[0].set_value(option).run()
            self.assertEqual(
                len(app_test.exception),
                0,
                msg=f"{page} raised a Streamlit exception",
            )
        self.assertEqual(
            {item.name for item in NAVIGATION_ITEMS},
            {
                "Overview",
                "Dataset Explorer",
                "Data Quality",
                "Crime Analysis",
                "Financial Fraud",
                "News Coverage",
                "Advanced EDA",
                "Machine Learning",
                "Insights & Reports",
            },
        )


if __name__ == "__main__":
    unittest.main()
