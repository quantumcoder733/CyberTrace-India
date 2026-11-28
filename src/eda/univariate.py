"""Univariate distributions and category/token frequencies."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.eda._common import category_frequency, multi_value_frequency, safe_stem, write_table
from src.eda.statistical_summary import summarize_numeric
from src.eda.visualization import plot_frequency, plot_numeric_distribution


def analyze_univariate(
    data: pd.DataFrame,
    dataset_name: str,
    tables_dir: str | Path,
    figures_dir: str | Path,
    numeric_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
    multi_value_columns: list[str] | None = None,
    id_column: str = "article_id",
) -> dict[str, Any]:
    """Generate numeric summaries, categorical frequencies, and selected plots."""
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    if numeric_columns is None:
        numeric_columns = [
            str(column)
            for column in data.select_dtypes(include=[np.number]).columns
            if not pd.api.types.is_bool_dtype(data[column].dtype)
        ]
    if categorical_columns is None:
        categorical_columns = [
            str(column)
            for column in data.select_dtypes(include=["object", "string", "category"]).columns
            if column not in {id_column, "api_url"}
        ]
    if multi_value_columns is None:
        multi_value_columns = []

    numeric_summary = summarize_numeric(data, numeric_columns, dataset_name)
    for column in numeric_summary.get("column", pd.Series(dtype="string")):
        plot_numeric_distribution(
            data[column],
            figure_root,
            f"{safe_stem(dataset_name)}_{safe_stem(column)}",
            f"{dataset_name}: {column}",
        )

    frequency_paths: list[Path] = []
    frequency_tables: dict[str, pd.DataFrame] = {}
    for column in categorical_columns:
        if column not in data:
            continue
        frequency = category_frequency(data, column, id_column=id_column)
        frequency_tables[column] = frequency
        write_table(
            frequency,
            table_root / f"{safe_stem(dataset_name)}_{safe_stem(column)}_frequency.csv",
        )
        if 1 < len(frequency) <= 30:
            path = plot_frequency(
                frequency,
                "value",
                "article_count",
                figure_root / f"{safe_stem(dataset_name)}_{safe_stem(column)}_frequency.png",
                f"{dataset_name}: {column} frequency (unique articles)",
            )
            if path:
                frequency_paths.append(path)

    multi_value_tables: dict[str, pd.DataFrame] = {}
    for column in multi_value_columns:
        if column not in data:
            continue
        frequency = multi_value_frequency(data, column, id_column=id_column)
        multi_value_tables[column] = frequency
        write_table(
            frequency,
            table_root / f"{safe_stem(dataset_name)}_{safe_stem(column)}_tokens.csv",
        )
        path = plot_frequency(
            frequency,
            "value",
            "article_count",
            figure_root / f"{safe_stem(dataset_name)}_{safe_stem(column)}_top_tokens.png",
            f"{dataset_name}: most frequent {column} tags (unique articles)",
        )
        if path:
            frequency_paths.append(path)

    if not numeric_summary.empty:
        write_table(
            numeric_summary,
            table_root / f"{safe_stem(dataset_name)}_numeric_summary.csv",
        )
    return {
        "numeric_summary": numeric_summary,
        "category_frequencies": frequency_tables,
        "multi_value_frequencies": multi_value_tables,
        "frequency_figure_paths": frequency_paths,
    }
