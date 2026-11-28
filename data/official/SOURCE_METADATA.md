# Official NCRB / I4C data — source metadata

## Source and publication

- **Source organization:** Ministry of Home Affairs (MHA), Government of India; statistical figures are attributed by the release to the National Crime Records Bureau (NCRB), with I4C operating the separate complaint and financial-fraud systems.
- **Official release title:** “NATIONAL CYBER CRIME DATA”
- **PIB release:** [Press Information Bureau release 2287039](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2287039&lang=1&reg=48)
- **Publication date:** 21 July 2026, 4:02 PM (PIB Delhi; as displayed on the release page).
- **Report year:** 2024 (the release states that the latest published NCRB “Crime in India” report is for 2024).
- **NCRB table:** [Table 9A.1 PDF](https://www.ncrb.mha.gov.in/uploads/files/TABLE9A12.pdf), also archived as [`ncrb_table_9a1_source.pdf`](./ncrb_table_9a1_source.pdf).
- **Portal checked for context:** [National Cyber Crime Reporting Portal](https://cybercrime.gov.in/home); the landing page describes complaint reporting and helpline 1930 but does not publish an annual financial-fraud series there.
- **Accessed:** 27 November 2026.

The PIB release says its State/UT and crime-head annexures cover cases registered under cyber crimes “involving communication devices as medium/target” from 2020 to 2024. It attributes these statistics to the NCRB *Crime in India* publication. Its note says “As per data provided by States/UTs.”

## Structured files

### `ncrb_state_wise_2020_2024.csv`

- One row for each of the 28 States and 8 Union Territories, plus the three official subtotal rows.
- `cases_2020` through `cases_2024` reproduce the PIB Annexure-I values.
- `region_type` distinguishes `State`, `Union Territory`, and the three `Official total - ...` rows. The total rows are retained for transparent reconciliation; exclude them when counting jurisdictions.
- `population_2024_lakhs`, `crime_rate_2024_per_lakh`, and `chargesheeting_rate_2024` are reproduced from NCRB Table 9A.1 only. The table covers 2022–2024 cases and supplies mid-year projected population in lakhs and 2024 rates; it does not supply these extra fields for 2020–2021.
- Table 9A.1 footnote defines crime rate as crimes per one lakh of population and cites the Report of the Technical Group on Population Projections (July 2020), National Commission on Population, Ministry of Health and Family Welfare. The reported chargesheeting-rate figures are copied as numeric values under the source label; no independent chargesheeting calculation was possible from the supplied annexures.
- A source dash (`-`) in chargesheeting rate is represented as a blank/missing CSV value, not zero. It occurs for Manipur and Lakshadweep. The source's explicit case count `0` for Lakshadweep in 2024 remains zero.

### `ncrb_crime_heads_2020_2024.csv`

- Contains all 31 numbered crime-head rows, the source subtotals for sections A, B, and C, and the published all-India total.
- `record_type` marks detail rows, section subtotals, and the all-India total.
- A dash (`-`) from Annexure-II is missing/unavailable, represented by a blank CSV cell. It is not replaced by zero. Explicit `0` values in the source remain numeric zero.

### `i4c_financial_fraud_aggregates.csv`

- Holds only the aggregate financial-fraud facts stated in the same PIB release; it is deliberately separate from NCRB registered cases.
- For 2021–2025 the release reports **more than** 6,589,201 financial-fraud complaints on NCRP, **more than** INR 55,050 crore reported, **more than** INR 8,189 crore marked as lien, and **more than** 195,760 FIRs registered.
- It also states that, as of 30 June 2026, more than INR 11,158 crore was saved in more than 32.80 lakh complaints under CFCFRMS. Those are cumulative “as of” statements, not annual values, and are kept as separate measures.
- `value` preserves the number as a text value, `qualifier` preserves “more than”, `value_unit` preserves the stated unit, and `source_text` retains the corresponding source wording. Reported amount is not a verified final victim loss; lien and saved amounts are different measures.
- No annual breakdown for complaints or reported losses was found in the cited PIB release or on the reviewed NCRP landing page. No annual values have been estimated or interpolated.

## Extraction method

`src/acquire_ncrb_data.py` downloads the PIB release HTML and the official NCRB PDF from the URLs above. It parses the first two top-level PIB tables as Annexure-I and Annexure-II using Python's standard-library HTML parser, and extracts Table 9A.1 text from the PDF using `pypdf`. It standardizes only structural formatting required to create CSV columns; names, counts, and rates are not reclassified or inferred.

The script maps source dashes to missing values, retains official subtotals and totals, and checks all counts and source coverage before writing the CSV files. If source headers, row coverage, table totals, cross-source 2022–2024 counts, or rate/population consistency checks fail, it raises an error and does not write new tables. Run it from the project root with:

```powershell
python -m src.acquire_ncrb_data
```

Dependencies are listed in the project `requirements.txt`.

## Validation results

All checks passed against the retrieved official sources:

| Report year | Total States | Total UTs | All India |
|---:|---:|---:|---:|
| 2020 | 49,708 | 327 | 50,035 |
| 2021 | 52,430 | 544 | 52,974 |
| 2022 | 64,907 | 986 | 65,893 |
| 2023 | 85,603 | 817 | 86,420 |
| 2024 | 101,118 | 810 | 101,928 |

- All **28 States and 8 Union Territories (36 total)** in Annexure-I are present exactly once.
- State rows sum to the official State subtotal; UT rows sum to the official UT subtotal; these subtotals sum to the official All India total for each year.
- All 36 State/UT values and all three subtotals for 2022, 2023, and 2024 match the corresponding counts in NCRB Table 9A.1.
- Annexure-II has 31 unique numbered crime heads. Its section subtotals A+B+C match its All India total for every year, and that total matches Annexure-I's All India total for each year.
- The 2024 detail rows sum to the reported 2024 subtotal within each of sections A, B, and C. Earlier detail-level totals are not independently recomputed where source dashes occur.
- Each 2024 reported crime rate is consistent with the cases and population shown to one decimal place, allowing for rounding in both source values. Population/rate source values are retained as published.
- Source dashes remain missing: there are 20 dash-valued crime-head/year cells and two missing 2024 chargesheeting-rate values.
- No discrepancies were found in the checks above. This validates transcription and arithmetic, not the underlying administrative collection process.

## Definitions and limitations

- The NCRB table counts **registered cases**, not NCRP complaints, articles, victims, offenders, or financial transactions. A registered case is an administrative/legal measure and should not be equated with an individual event or a news article.
- The “cyber crimes” scope is the release's stated scope (communication devices as medium/target), not every possible cyber-enabled offence.
- I4C/NCRP/CFCFRMS complaints and monetary measures have distinct reporting and operational definitions. The PIB release provides five-year or cumulative aggregate lower bounds in the statements above, not a consistent annual time series.
- The release states that States/UTs provide the data. Differences in recording, reporting, and administrative practice may affect comparisons. The NCRB PDF explicitly cautions that States/UTs may not be compared purely on crime figures.
- The PDF's population values are projections, not census counts. Rates and chargesheeting rates should be interpreted with the report's stated year, units, and rounding.
- Table 9A.1 only provides the additional population and 2024 rate fields; these are left blank in the total rows only if the official PDF lacks them. The 2020–2021 extra rate fields are blank because they are not reported in that table.
