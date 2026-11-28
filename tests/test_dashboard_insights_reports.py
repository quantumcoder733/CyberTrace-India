"""Tests for source-separated executive insights and project downloads."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from src.dashboard.data_service import load_i4c_data, load_ncrb_data
from src.dashboard.insights_service import (
    METHODOLOGY_STEPS,
    calculate_eda_findings,
    calculate_i4c_findings,
    calculate_ml_findings,
    calculate_news_findings,
    calculate_ncrb_findings,
    chart_export_availability,
    discover_reports,
    discover_visualizations,
    figure_to_html_bytes,
    i4c_chart_values,
    load_eda_table,
    read_project_asset,
)
from src.dashboard.ml_service import load_ml_experiment_artifacts
from src.dashboard.news_service import load_processed_news_data
from src.dashboard.navigation import NAVIGATION_ITEMS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InsightsCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.state_data, cls.crime_data = load_ncrb_data()
        cls.i4c_data = load_i4c_data()
        cls.news_data = load_processed_news_data()
        cls.ml_artifacts = load_ml_experiment_artifacts()

    def test_ncrb_insights_are_dynamic_and_use_registered_case_totals(self) -> None:
        findings = calculate_ncrb_findings(self.state_data, self.crime_data)
        self.assertEqual(findings["latest_metrics"]["year"], 2024)
        self.assertEqual(findings["latest_metrics"]["registered_cases"], 101_928)
        self.assertAlmostEqual(
            findings["latest_metrics"]["year_over_year_change_pct"],
            (101_928 - 86_420) / 86_420 * 100,
        )
        self.assertEqual(findings["highest_state"]["state_ut"], "Telangana")
        self.assertEqual(findings["largest_crime_head"]["crime_head"], "Computer Related Offences")
        self.assertTrue(findings["crime_head_reconciliation"]["reconciles"])

    def test_i4c_statements_preserve_qualifiers_periods_and_source_units(self) -> None:
        findings = calculate_i4c_findings(self.i4c_data)
        values = {item["measure"]: item for item in findings["cards"]}
        self.assertEqual(
            values["financial_fraud_complaints"]["display_value"],
            "More than 6,589,201 complaints",
        )
        self.assertIn("2021–2025 aggregate", values["financial_fraud_complaints"]["context"])
        self.assertEqual(
            values["financial_amount_saved"]["display_value"],
            "More than ₹11,158 crore",
        )
        self.assertIn("30 Jun 2026", values["financial_amount_saved"]["context"])
        chart_values = i4c_chart_values(self.i4c_data)
        self.assertEqual(chart_values["reported_financial_amount"]["value"], 55_050)
        self.assertEqual(chart_values["amount_marked_as_lien"]["value"], 8_189)
        self.assertEqual(chart_values["financial_amount_saved"]["value"], 11_158)
        self.assertNotEqual(
            values["amount_marked_as_lien"]["measure"],
            values["financial_amount_saved"]["measure"],
        )

    def test_news_insights_count_article_metadata_and_source_tone(self) -> None:
        findings = calculate_news_findings(self.news_data)
        self.assertEqual(findings["overview"]["article_count"], 24_600)
        self.assertEqual(findings["top_theme"]["value"], "cybercrime laws and digital forensics")
        self.assertEqual(findings["top_organisation"]["value"], "sim")
        self.assertEqual(findings["top_tone"]["value"], "negative")
        tone_counts = findings["tones"].set_index("value")["article_count"].to_dict()
        self.assertEqual(tone_counts["negative"], 19_861)
        self.assertEqual(tone_counts["neutral"], 119)
        self.assertIn("country", findings["geography"])
        self.assertTrue(findings["time_series"]["yearly"]["complete_calendar_year"].isin([True, False]).all())

    def test_eda_findings_use_existing_tables_and_report_review_flags(self) -> None:
        tables = {
            name: load_eda_table(name)
            for name in (
                "data_quality_summary.csv",
                "missingness_by_column.csv",
                "outlier_review_flags.csv",
                "processed_news_sample_numeric_summary.csv",
                "processed_news_sample_numeric_association.csv",
                "ncrb_2024_state-ut_measures_spearman_correlation.csv",
                "processed_news_sample_monthly_trend.csv",
                "monthly_monthly_source_series.csv",
            )
        }
        findings = calculate_eda_findings(self.news_data, tables)
        self.assertTrue(findings["available"])
        self.assertEqual(findings["quality"]["rows"], 24_600)
        self.assertEqual(findings["quality"]["exact_duplicate_rows_keep_all"], 0)
        self.assertEqual(
            findings["evidence"]["priority_outlier_review"].iloc[0]["flagged_count"],
            404,
        )
        comparison = findings["evidence"]["supporting_monthly_comparison"]
        self.assertEqual(comparison["exact_monthly_count_matches"], 0)
        self.assertEqual(comparison["supporting_aggregate_total"], 97_895)
        self.assertEqual(comparison["sample_article_total"], 24_600)

    def test_ml_findings_extract_saved_metrics_without_training(self) -> None:
        findings = calculate_ml_findings(self.ml_artifacts)
        self.assertEqual(findings["selected_model"], "LinearSVC")
        self.assertEqual(findings["feature_count"], 815)
        self.assertAlmostEqual(findings["metrics"]["selected"]["accuracy"], 0.7772175108870043)
        self.assertAlmostEqual(findings["metrics"]["baseline"]["accuracy"], 0.831308732523493)
        self.assertAlmostEqual(findings["neutral_metrics"]["f1"], 0.00963855421686747)
        self.assertEqual(len(findings["comparison"]), 4)

    def test_source_calculations_handle_empty_inputs_and_stay_separate(self) -> None:
        empty_ncrb = calculate_ncrb_findings(pd.DataFrame(), pd.DataFrame())
        empty_i4c = calculate_i4c_findings(pd.DataFrame())
        empty_news = calculate_news_findings(pd.DataFrame())
        empty_eda = calculate_eda_findings(pd.DataFrame(), {})
        empty_ml = calculate_ml_findings(None)
        self.assertTrue(empty_ncrb["trend"].empty)
        self.assertEqual(empty_i4c["cards"], [])
        self.assertEqual(empty_news["overview"]["article_count"], 0)
        self.assertFalse(empty_eda["available"])
        self.assertFalse(empty_ml["available"])
        self.assertEqual(
            set(calculate_i4c_findings(self.i4c_data)["statements"]["measure"]),
            set(self.i4c_data["measure"]),
        )
        self.assertNotIn(
            "registered_cases",
            calculate_i4c_findings(self.i4c_data)["statements"].columns,
        )


class InsightsDownloadTests(unittest.TestCase):
    def test_report_discovery_includes_available_and_missing_files(self) -> None:
        reports = {item.relative_path: item for item in discover_reports()}
        self.assertTrue(reports["DATA_SOURCES.md"].available)
        self.assertTrue(reports["DATASET_AUDIT.md"].available)
        self.assertTrue(reports["reports/dashboard_insights_reports_report.md"].available)
        with tempfile.TemporaryDirectory() as temporary:
            missing = discover_reports(Path(temporary))
            self.assertTrue(missing)
            self.assertTrue(all(not item.available for item in missing))

    def test_report_download_bytes_are_read_only_and_confined_to_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "reports" / "sample.md"
            target.parent.mkdir()
            target.write_bytes(b"# audit\n")
            self.assertEqual(read_project_asset("reports/sample.md", root), b"# audit\n")
            with self.assertRaises(FileNotFoundError):
                read_project_asset("reports/missing.md", root)
            with self.assertRaises(ValueError):
                read_project_asset("../outside.md", root)

    def test_chart_export_availability_and_html_download(self) -> None:
        availability = chart_export_availability()
        self.assertTrue(availability["html"])
        self.assertGreater(availability["existing_png_count"], 0)
        self.assertIsInstance(availability["plotly_png_renderer"], bool)
        figure = go.Figure(go.Bar(x=["A"], y=[1]))
        exported = figure_to_html_bytes(figure)
        self.assertIn(b"<html", exported.lower())
        self.assertIn(b"plotly", exported.lower())

    def test_visualization_inventory_labels_project_chart_groups(self) -> None:
        visualizations = discover_visualizations()
        categories = {entry.category for entry in visualizations}
        self.assertIn("NCRB analysis", categories)
        self.assertIn("News coverage", categories)
        self.assertIn("Machine learning", categories)
        self.assertTrue(all(entry.available for entry in visualizations))

    def test_methodology_covers_source_to_dashboard_workflow(self) -> None:
        titles = {step["title"] for step in METHODOLOGY_STEPS}
        self.assertTrue(
            {
                "Data acquisition",
                "Dataset auditing",
                "Data cleaning",
                "Data validation",
                "Exploratory Data Analysis",
                "Feature engineering",
                "Machine learning",
                "Model evaluation",
                "Dashboard development",
            }.issubset(titles)
        )


class InsightsPageAppTests(unittest.TestCase):
    def test_insights_reports_page_renders_from_dashboard_navigation(self) -> None:
        self.assertIn(
            "Insights & Reports",
            {item.name for item in NAVIGATION_ITEMS},
        )
        app_test = AppTest.from_file(
            str(PROJECT_ROOT / "app.py"),
            default_timeout=120,
        )
        app_test.run()
        selected = next(
            option
            for option in app_test.radio[0].options
            if str(option).endswith("Insights & Reports")
        )
        app_test.radio[0].set_value(selected).run()
        self.assertEqual(
            len(app_test.exception),
            0,
            msg="Insights & Reports raised a Streamlit exception",
        )
        self.assertTrue(
            any("Insights &amp; Reports" in markdown.value for markdown in app_test.markdown)
        )


if __name__ == "__main__":
    unittest.main()
