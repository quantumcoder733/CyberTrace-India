"""Deterministic calendar features for the source-tone metadata task."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


TEMPORAL_FEATURE_NAMES = (
    "calendar__year_standardized",
    "calendar__month_sin",
    "calendar__month_cos",
    "calendar__weekday_sin",
    "calendar__weekday_cos",
)


@dataclass(frozen=True)
class TemporalFeatureResult:
    """Calendar feature values and train-only scaling parameters."""

    values: pd.DataFrame
    year_mean: float
    year_scale: float


def build_temporal_features(
    dates: pd.Series,
    training_mask: pd.Series,
) -> TemporalFeatureResult:
    """Encode publication time without learning statistics from held-out years.

    The year is standardized using training rows only. Month and weekday use
    sine/cosine pairs so the end and start of each cycle remain neighbors.
    """
    parsed = pd.to_datetime(dates, errors="coerce")
    if parsed.isna().any():
        raise ValueError("Publication dates must all be valid before feature creation.")

    mask = pd.Series(training_mask, index=dates.index, dtype="bool")
    if len(mask) != len(parsed) or not mask.any():
        raise ValueError("A non-empty, row-aligned training mask is required.")

    years = parsed.dt.year.astype("float64")
    training_years = years.loc[mask]
    year_mean = float(training_years.mean())
    year_scale = float(training_years.std(ddof=0))
    if not np.isfinite(year_scale) or year_scale == 0:
        year_scale = 1.0

    values = transform_temporal_features(dates, year_mean, year_scale)
    return TemporalFeatureResult(values, year_mean, year_scale)


def transform_temporal_features(
    dates: pd.Series,
    year_mean: float,
    year_scale: float,
) -> pd.DataFrame:
    """Apply previously learned year scaling and cyclical calendar encoding."""
    parsed = pd.to_datetime(dates, errors="coerce")
    if parsed.isna().any():
        raise ValueError("Publication dates must all be valid before feature creation.")
    if not np.isfinite(year_mean) or not np.isfinite(year_scale) or year_scale <= 0:
        raise ValueError("Saved year-scaling parameters must be finite and positive.")

    years = parsed.dt.year.astype("float64")
    month_angle = 2.0 * np.pi * (parsed.dt.month.astype("float64") - 1) / 12.0
    weekday_angle = 2.0 * np.pi * parsed.dt.dayofweek.astype("float64") / 7.0
    return pd.DataFrame(
        {
            "calendar__year_standardized": (years - year_mean) / year_scale,
            "calendar__month_sin": np.sin(month_angle),
            "calendar__month_cos": np.cos(month_angle),
            "calendar__weekday_sin": np.sin(weekday_angle),
            "calendar__weekday_cos": np.cos(weekday_angle),
        },
        index=dates.index,
        dtype="float32",
    )
