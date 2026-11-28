"""Tests for official NCRB source parsing and checked deliverables."""

import unittest

import pandas as pd

from src.acquire_ncrb_data import (
    CRIME_COLUMNS,
    OFFICIAL_DIR,
    STATE_COLUMNS,
    YEAR_COLUMNS,
    _parse_number,
    parse_ncrb_pdf,
    validate_official_tables,
)


class NcrbSourceTests(unittest.TestCase):
    def test_source_dash_is_missing_not_zero(self) -> None:
        self.assertTrue(pd.isna(_parse_number("-", integer=False)))
        self.assertEqual(_parse_number("0"), 0)

    def test_state_dataset_coverage_and_published_totals(self) -> None:
        path = OFFICIAL_DIR / "ncrb_state_wise_2020_2024.csv"
        states = pd.read_csv(path, dtype={"state_ut": "string"})

        self.assertEqual(list(states.columns), STATE_COLUMNS)
        entities = states.loc[states["region_type"].isin(["State", "Union Territory"])]
        self.assertEqual(len(entities), 36)
        self.assertEqual(entities["state_ut"].nunique(), 36)
        self.assertEqual(int((entities["region_type"] == "State").sum()), 28)
        self.assertEqual(int((entities["region_type"] == "Union Territory").sum()), 8)
        expected_totals = {
            "2020": (49708, 327, 50035),
            "2021": (52430, 544, 52974),
            "2022": (64907, 986, 65893),
            "2023": (85603, 817, 86420),
            "2024": (101118, 810, 101928),
        }
        for year, expected in expected_totals.items():
            column = f"cases_{year}"
            total_states = int(
                states.loc[states["region_type"] == "Official total - States", column].iloc[0]
            )
            total_uts = int(
                states.loc[
                    states["region_type"] == "Official total - Union Territories", column
                ].iloc[0]
            )
            total_india = int(
                states.loc[states["region_type"] == "Official total - All India", column].iloc[0]
            )
            self.assertEqual((total_states, total_uts, total_india), expected)
            self.assertEqual(
                int(entities.loc[entities["region_type"] == "State", column].sum()),
                total_states,
            )
            self.assertEqual(
                int(entities.loc[entities["region_type"] == "Union Territory", column].sum()),
                total_uts,
            )

    def test_crime_head_subtotals_and_missing_values(self) -> None:
        path = OFFICIAL_DIR / "ncrb_crime_heads_2020_2024.csv"
        crimes = pd.read_csv(path)
        self.assertEqual(list(crimes.columns), CRIME_COLUMNS)
        self.assertEqual(len(crimes), 35)
        details = crimes.loc[crimes["record_type"] == "Crime head"]
        self.assertEqual(len(details), 31)
        self.assertEqual(details["crime_head"].nunique(), 31)
        unavailable = crimes.loc[
            crimes["crime_head"] == "Breach of Confidentiality & Privacy"
        ].iloc[0]
        self.assertTrue(pd.isna(unavailable["cases_2020"]))
        self.assertEqual(int(unavailable["cases_2024"]), 37)
        self.assertEqual(int(crimes.loc[crimes["crime_head"] == "Fraud", "cases_2024"].iloc[0]), 29758)
        for year in range(2020, 2025):
            column = f"cases_{year}"
            grand_total = int(
                crimes.loc[
                    crimes["record_type"] == "Official total - All India", column
                ].iloc[0]
            )
            section_total = int(
                crimes.loc[crimes["record_type"] == "Section subtotal", column].sum()
            )
            self.assertEqual(section_total, grand_total)

    def test_pdf_metadata_and_cross_source_validation(self) -> None:
        pdf_path = OFFICIAL_DIR / "ncrb_table_9a1_source.pdf"
        pdf_metrics = parse_ncrb_pdf(pdf_path.read_bytes())
        state_frame = pd.read_csv(
            OFFICIAL_DIR / "ncrb_state_wise_2020_2024.csv",
            dtype={"state_ut": "string"},
        )
        crime_frame = pd.read_csv(
            OFFICIAL_DIR / "ncrb_crime_heads_2020_2024.csv",
            dtype={"crime_head": "string", "record_type": "string"},
        )
        validation = validate_official_tables(
            state_frame.to_dict(orient="records"),
            crime_frame.to_dict(orient="records"),
            pdf_metrics,
        )
        self.assertEqual(validation["state_ut_count"], 36)
        self.assertEqual(validation["crime_head_count"], 31)
        self.assertEqual(validation["annual_totals"]["2024"]["all_india"], 101928)
        self.assertEqual(validation["chargesheeting_missing"], ["Lakshadweep", "Manipur"])
        self.assertEqual(validation["crime_detail_dashes"], 20)
        self.assertEqual(len(YEAR_COLUMNS), 5)

    def test_financial_aggregates_are_qualified_and_not_annualized(self) -> None:
        path = OFFICIAL_DIR / "i4c_financial_fraud_aggregates.csv"
        data = pd.read_csv(path, dtype="string")
        period_rows = data.loc[data["period_start_year"].notna()]
        self.assertEqual(set(period_rows["period_start_year"]), {"2021"})
        self.assertEqual(set(period_rows["period_end_year"]), {"2025"})
        self.assertTrue(data["qualifier"].eq("more than").all())
        complaint_count = data.loc[
            data["measure"] == "financial_fraud_complaints", "value"
        ].iloc[0]
        self.assertEqual(complaint_count, "6589201")
        self.assertFalse(data["measure"].str.contains("annual", case=False).any())


if __name__ == "__main__":
    unittest.main()
