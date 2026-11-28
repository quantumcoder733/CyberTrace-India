"""Matplotlib-only visualization helpers used by the EDA pipeline."""

from pathlib import Path
import inspect
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_figure(figure: plt.Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_missingness(
    missingness: pd.DataFrame,
    output_path: str | Path,
    title: str,
) -> Path | None:
    if missingness.empty or "missing_pct" not in missingness:
        return None
    plotted = missingness.loc[missingness["missing_pct"] > 0].sort_values("missing_pct")
    if plotted.empty:
        return None
    figure, axis = plt.subplots(figsize=(9, max(3.2, 0.28 * len(plotted))))
    axis.barh(plotted["column"], plotted["missing_pct"], color="#d97706")
    axis.set_xlabel("Missing values (%)")
    axis.set_title(title)
    axis.set_xlim(0, 100)
    axis.grid(axis="x", alpha=0.2)
    return save_figure(figure, output_path)


def plot_numeric_distribution(
    values: pd.Series,
    output_dir: str | Path,
    stem: str,
    label: str,
) -> list[Path]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return []
    output = Path(output_dir)
    paths = []
    bins = min(max(int(numeric.nunique()), 5), 30)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.hist(numeric, bins=bins, color="#2563eb", edgecolor="white")
    axis.set(title=f"{label} distribution", xlabel=label, ylabel="Observations")
    axis.grid(axis="y", alpha=0.2)
    paths.append(save_figure(figure, output / f"{stem}_histogram.png"))

    figure, axis = plt.subplots(figsize=(8, 3.2))
    if "orientation" in inspect.signature(axis.boxplot).parameters:
        axis.boxplot(numeric, orientation="horizontal", showfliers=True)
    else:
        axis.boxplot(numeric, vert=False, showfliers=True)
    axis.set(title=f"{label} box plot (flags are not invalid values)", xlabel=label)
    axis.grid(axis="x", alpha=0.2)
    paths.append(save_figure(figure, output / f"{stem}_boxplot.png"))
    return paths


def plot_frequency(
    data: pd.DataFrame,
    label_column: str,
    count_column: str,
    output_path: str | Path,
    title: str,
    limit: int = 20,
    count_label: str = "Unique articles / records",
) -> Path | None:
    if data.empty:
        return None
    plotted = data.nlargest(limit, count_column).sort_values(count_column)
    figure, axis = plt.subplots(figsize=(9, max(3.5, 0.32 * len(plotted))))
    axis.barh(plotted[label_column].astype(str), plotted[count_column], color="#0f766e")
    axis.set(title=title, xlabel=count_label)
    axis.grid(axis="x", alpha=0.2)
    return save_figure(figure, output_path)


def plot_time_series(
    data: pd.DataFrame,
    date_column: str,
    value_column: str,
    output_path: str | Path,
    title: str,
    rolling: pd.Series | None = None,
    rolling_label: str = "12-month rolling mean",
) -> Path | None:
    if data.empty:
        return None
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(data[date_column], data[value_column], color="#2563eb", linewidth=1.2)
    if rolling is not None:
        axis.plot(
            data[date_column],
            rolling,
            color="#dc2626",
            linewidth=2,
            label=rolling_label,
        )
        axis.legend()
    axis.set(title=title, xlabel="Date", ylabel=value_column.replace("_", " ").title())
    axis.grid(alpha=0.2)
    figure.autofmt_xdate()
    return save_figure(figure, output_path)


def plot_heatmap(
    correlation: pd.DataFrame,
    output_path: str | Path,
    title: str,
) -> Path | None:
    if correlation.empty or correlation.shape[1] < 2:
        return None
    width = max(6, min(12, 1.1 * len(correlation.columns)))
    figure, axis = plt.subplots(figsize=(width, width * 0.78))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(np.arange(len(correlation.columns)))
    axis.set_yticks(np.arange(len(correlation.index)))
    axis.set_xticklabels(correlation.columns, rotation=45, ha="right")
    axis.set_yticklabels(correlation.index)
    for row in range(len(correlation.index)):
        for column in range(len(correlation.columns)):
            value = correlation.iloc[row, column]
            if pd.notna(value):
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="Spearman correlation")
    return save_figure(figure, output_path)


def plot_scatter(
    x: pd.Series,
    y: pd.Series,
    output_path: str | Path,
    xlabel: str,
    ylabel: str,
    title: str,
) -> Path | None:
    pairs = pd.DataFrame({"x": x, "y": y}).apply(pd.to_numeric, errors="coerce").dropna()
    if len(pairs) < 2:
        return None
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(pairs["x"], pairs["y"], alpha=0.75, color="#7c3aed")
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
    axis.grid(alpha=0.2)
    return save_figure(figure, output_path)


def plot_month_of_year(
    data: pd.DataFrame,
    output_path: str | Path,
    title: str,
) -> Path | None:
    if data.empty:
        return None
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(data["month"], data["mean_articles"], color="#0891b2")
    axis.set(title=title, xlabel="Calendar month", ylabel="Mean articles per month")
    axis.set_xticks(data["month"])
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    axis.set_xticklabels([month_labels[int(month) - 1] for month in data["month"]])
    axis.grid(axis="y", alpha=0.2)
    return save_figure(figure, output_path)


def plot_group_lines(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    group_column: str,
    groups: Iterable[str],
    output_path: str | Path,
    title: str,
) -> Path | None:
    selected = data.loc[data[group_column].isin(groups)]
    if selected.empty:
        return None
    figure, axis = plt.subplots(figsize=(11, 6))
    for group, rows in selected.groupby(group_column):
        axis.plot(rows[x_column], rows[y_column], marker="o", linewidth=1.4, label=str(group))
    axis.set(title=title, xlabel=x_column, ylabel=y_column.replace("_", " ").title())
    axis.legend(fontsize=8, ncol=2)
    axis.grid(alpha=0.2)
    return save_figure(figure, output_path)
