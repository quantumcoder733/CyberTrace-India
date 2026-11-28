"""Geographic label coverage for news and jurisdiction comparisons for NCRB."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.eda._common import category_frequency, safe_stem, write_table
from src.eda.visualization import plot_frequency


GEOGRAPHIC_COLUMNS = ("country", "continent", "state", "city")


def analyze_news_geography(
    data: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
    dataset_name: str = "news article sample",
) -> dict[str, Any]:
    """Describe geographic labels attached to article metadata, not event locations."""
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    prefix = safe_stem(dataset_name)
    coverage = []
    frequencies: dict[str, pd.DataFrame] = {}
    for column in GEOGRAPHIC_COLUMNS:
        if column not in data:
            continue
        coverage.append(
            {
                "field": column,
                "articles_with_label": int(data[column].notna().sum()),
                "missing_articles": int(data[column].isna().sum()),
                "unique_labels": int(data[column].nunique(dropna=True)),
            }
        )
        frequency = category_frequency(data, column)
        frequencies[column] = frequency
        write_table(frequency, table_root / f"{prefix}_{column}_labels.csv")
        if column in {"country", "state"}:
            plot_frequency(
                frequency,
                "value",
                "article_count",
                figure_root / f"{prefix}_{column}_labels_top.png",
                f"{dataset_name}: most frequent {column} labels (not verified locations)",
                limit=15,
            )
    coverage_table = pd.DataFrame(coverage)
    write_table(coverage_table, table_root / f"{prefix}_geographic_coverage.csv")
    return {
        "coverage": coverage_table,
        "frequencies": frequencies,
        "interpretation_note": (
            "News geography is metadata attached to article records. It is not assumed to be "
            "the location of a victim, offender, incident, or police jurisdiction; no map is "
            "generated from these fields."
        ),
    }


def analyze_ncrb_geography(
    state_data: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, Any]:
    """Rank official State/UT registered-case counts without mixing total rows."""
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    entities = state_data.loc[
        state_data["region_type"].isin(["State", "Union Territory"])
    ].copy()
    case_columns = [column for column in entities if str(column).startswith("cases_")]
    long = entities.melt(
        id_vars=["state_ut", "region_type"],
        value_vars=case_columns,
        var_name="year",
        value_name="registered_cases",
    )
    long["year"] = long["year"].str.replace("cases_", "", regex=False).astype(int)
    long["registered_cases"] = pd.to_numeric(long["registered_cases"], errors="coerce")
    long["rank"] = long.groupby("year")["registered_cases"].rank(
        method="min", ascending=False
    )
    ranks = long.sort_values(["year", "rank", "state_ut"])
    latest = ranks.loc[ranks["year"].eq(ranks["year"].max())].head(15)
    write_table(ranks, table_root / "ncrb_jurisdiction_rankings_by_year.csv")
    write_table(latest, table_root / "ncrb_jurisdiction_ranking_latest_year.csv")
    plot_frequency(
        latest.rename(
            columns={"state_ut": "jurisdiction", "registered_cases": "case_count"}
        ),
        "jurisdiction",
        "case_count",
        figure_root / "ncrb_jurisdiction_comparison_latest_year.png",
        "NCRB registered cases: highest 15 State/UT counts (latest year)",
        limit=15,
        count_label="Registered cases",
    )
    return {
        "jurisdiction_count": int(len(entities)),
        "yearly_rankings": ranks,
        "latest_year": int(ranks["year"].max()) if not ranks.empty else None,
        "interpretation_note": (
            "Counts are registered cases as published. They are not per-capita risk; "
            "the source cautions against comparing jurisdictions on case counts alone."
        ),
    }
