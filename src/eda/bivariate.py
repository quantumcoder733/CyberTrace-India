"""Pairwise associations and grouped comparisons."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.eda._common import safe_stem, write_table


def _cramers_v(crosstab: pd.DataFrame) -> float | None:
    observed = crosstab.to_numpy(dtype="float64")
    if observed.size == 0 or observed.shape[0] < 2 or observed.shape[1] < 2:
        return None
    total = observed.sum()
    if total == 0:
        return None
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    valid = expected > 0
    chi_square = float(np.sum(((observed - expected) ** 2)[valid] / expected[valid]))
    denominator = total * min(observed.shape[0] - 1, observed.shape[1] - 1)
    return float(np.sqrt(chi_square / denominator)) if denominator > 0 else None


def analyze_bivariate(
    data: pd.DataFrame,
    dataset_name: str,
    tables_dir: str | Path,
    numeric_pair: tuple[str, str] | None = None,
    numeric_by_category: tuple[str, str] | None = None,
    categorical_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Create limited, explicitly selected pairwise analysis for one dataset."""
    root = Path(tables_dir)
    root.mkdir(parents=True, exist_ok=True)
    output: dict[str, Any] = {}
    prefix = safe_stem(dataset_name)

    if numeric_pair and all(column in data for column in numeric_pair):
        x_name, y_name = numeric_pair
        pairs = data[[x_name, y_name]].apply(pd.to_numeric, errors="coerce").dropna()
        rho = (
            float(pairs[x_name].corr(pairs[y_name], method="spearman"))
            if len(pairs) > 2
            else np.nan
        )
        result = pd.DataFrame(
            [
                {
                    "dataset": dataset_name,
                    "x": x_name,
                    "y": y_name,
                    "method": "Spearman rank correlation",
                    "observations": int(len(pairs)),
                    "correlation": rho,
                    "interpretation": (
                        "Descriptive association only; it does not establish causality."
                    ),
                }
            ]
        )
        write_table(result, root / f"{prefix}_numeric_association.csv")
        output["numeric_association"] = result

    if numeric_by_category and all(column in data for column in numeric_by_category):
        numeric_column, category_column = numeric_by_category
        rows = data[[numeric_column, category_column]].copy()
        rows[numeric_column] = pd.to_numeric(rows[numeric_column], errors="coerce")
        rows[category_column] = rows[category_column].astype("string")
        grouped = (
            rows.dropna()
            .groupby(category_column, observed=True)[numeric_column]
            .agg(count="count", mean="mean", median="median", minimum="min", maximum="max")
            .reset_index()
            .sort_values(category_column)
        )
        write_table(grouped, root / f"{prefix}_{numeric_column}_by_{category_column}.csv")
        output["numeric_by_category"] = grouped

    if categorical_pair and all(column in data for column in categorical_pair):
        row_column, column_column = categorical_pair
        rows = data[[row_column, column_column]].dropna().astype("string")
        counts = pd.crosstab(rows[row_column], rows[column_column], dropna=False)
        proportions = pd.crosstab(
            rows[row_column], rows[column_column], normalize="index", dropna=False
        )
        counts.to_csv(root / f"{prefix}_{row_column}_by_{column_column}_crosstab.csv")
        proportions.to_csv(
            root / f"{prefix}_{row_column}_by_{column_column}_row_share.csv"
        )
        output["categorical_crosstab"] = counts
        output["categorical_row_share"] = proportions
        output["categorical_association"] = {
            "row": row_column,
            "column": column_column,
            "observations": int(counts.to_numpy().sum()),
            "cramers_v": _cramers_v(counts),
            "interpretation": "Descriptive association only; categories may be dependent labels.",
        }

    return output
