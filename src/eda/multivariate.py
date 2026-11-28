"""Selected multi-variable descriptive correlations and pairwise plots."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.eda._common import safe_stem
from src.eda.visualization import plot_heatmap, plot_scatter


def analyze_multivariate(
    data: pd.DataFrame,
    dataset_name: str,
    numeric_columns: list[str],
    tables_dir: str | Path,
    figures_dir: str | Path,
    minimum_observations: int = 4,
) -> dict[str, Any]:
    """Calculate a Spearman matrix for an explicitly selected numeric subset."""
    available = [column for column in numeric_columns if column in data.columns]
    numeric = data[available].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] < 2 or len(numeric) < minimum_observations:
        return {
            "correlation": pd.DataFrame(),
            "observation_count": int(len(numeric)),
            "columns": list(numeric.columns),
            "reason": "Insufficient meaningful numeric variables or observations.",
        }

    correlation = numeric.corr(method="spearman", min_periods=minimum_observations)
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    prefix = safe_stem(dataset_name)
    correlation.to_csv(table_root / f"{prefix}_spearman_correlation.csv")
    plot_heatmap(
        correlation,
        figure_root / f"{prefix}_spearman_heatmap.png",
        f"{dataset_name}: Spearman associations (descriptive)",
    )

    scatter_paths = []
    if len(available) >= 2:
        for x_column, y_column in (
            (available[0], available[1]),
            (available[0], available[2]) if len(available) > 2 else (None, None),
        ):
            if x_column is None or y_column is None:
                continue
            path = plot_scatter(
                numeric[x_column],
                numeric[y_column],
                figure_root / f"{prefix}_{safe_stem(x_column)}_vs_{safe_stem(y_column)}.png",
                x_column.replace("_", " "),
                y_column.replace("_", " "),
                f"{dataset_name}: {y_column} vs {x_column} (descriptive)",
            )
            if path:
                scatter_paths.append(path)

    return {
        "correlation": correlation,
        "observation_count": int(len(numeric)),
        "columns": list(numeric.columns),
        "method": "Spearman rank correlation",
        "interpretation": (
            "Correlations are descriptive, not causal. Interpret case-count associations "
            "alongside population, definitions, and the small reporting window."
        ),
        "figure_paths": scatter_paths,
    }
