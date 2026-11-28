"""Read-only loading and presentation helpers for the saved tone experiment."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT
from src.models.evaluator import CLASS_ORDER
from src.models.prediction_pipeline import TonePredictionPipeline


MODEL_REPORT_DIR = PROJECT_ROOT / "reports" / "models"
TRAINED_MODEL_DIR = PROJECT_ROOT / "models" / "trained"
FEATURE_DIR = PROJECT_ROOT / "data" / "features"
_DISPLAY_NAMES = {
    "dummy_most_frequent": "DummyClassifier · most frequent",
    "logistic_regression": "Logistic Regression",
    "linear_svc": "LinearSVC",
    "multinomial_nb": "Multinomial Naive Bayes",
    "multinomial_naive_bayes": "Multinomial Naive Bayes",
}
VALIDATION_METRICS = {
    "validation_accuracy": "Accuracy",
    "validation_balanced_accuracy": "Balanced accuracy",
    "validation_macro_f1": "Macro F1",
    "validation_weighted_f1": "Weighted F1",
}


def _read_required_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required model report is unavailable: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Model report must contain a JSON object: {path.name}")
    return value


def _read_required_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required model artifact is unavailable: {path.name}")
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def load_ml_experiment_artifacts() -> dict[str, Any]:
    """Load existing reports and tabular artifacts; never fit or rewrite a model."""
    manifest_path = FEATURE_DIR / "news_tone_manifest.csv"
    return {
        "comparison": _read_required_csv(
            MODEL_REPORT_DIR / "validation_model_comparison.csv"
        ),
        "test_metrics": _read_required_json(
            MODEL_REPORT_DIR / "final_test_metrics.json"
        ),
        "selected_metadata": _read_required_json(
            TRAINED_MODEL_DIR / "selected_tone_model_metadata.json"
        ),
        "feature_metadata": _read_required_json(
            FEATURE_DIR / "news_tone_feature_metadata.json"
        ),
        "manifest": _read_required_csv(manifest_path),
        "coefficients": _read_required_csv(
            MODEL_REPORT_DIR / "model_coefficients.csv"
        ),
        "coefficient_rankings": _read_required_csv(
            MODEL_REPORT_DIR / "model_coefficient_rankings.csv"
        ),
        "test_explanations": _read_required_csv(
            MODEL_REPORT_DIR / "test_explanation_examples.csv"
        ),
    }


@st.cache_resource(show_spinner="Loading the saved inference pipeline…")
def load_tone_prediction_pipeline() -> TonePredictionPipeline:
    """Cache the saved model for inference; this does not train or alter it."""
    return TonePredictionPipeline.load()


def model_display_name(algorithm: str) -> str:
    """Map stored experiment identifiers to readable interface labels."""
    normalized = str(algorithm).strip().casefold().replace(" ", "_")
    return _DISPLAY_NAMES.get(normalized, str(algorithm).replace("_", " ").title())


def model_comparison_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """Select the saved best-validation configuration for each algorithm."""
    required = {"algorithm", "validation_macro_f1"}
    if comparison.empty or not required.issubset(comparison.columns):
        return pd.DataFrame(
            columns=["algorithm", "model", "selected_for_test", *VALIDATION_METRICS]
        )
    rows = []
    for algorithm, candidates in comparison.groupby("algorithm", sort=False):
        chosen = candidates
        if "best_validation_configuration" in candidates:
            is_best = (
                candidates["best_validation_configuration"]
                .astype("string")
                .str.casefold()
                .isin({"true", "1", "yes"})
            )
            if is_best.any():
                chosen = candidates.loc[is_best]
        chosen = chosen.sort_values(
            "validation_macro_f1",
            ascending=False,
            kind="stable",
        ).iloc[0]
        row: dict[str, Any] = {
            "algorithm": str(algorithm),
            "model": model_display_name(str(algorithm)),
            "selected_for_test": bool(
                str(chosen.get("selected_for_test", False)).casefold()
                in {"true", "1", "yes"}
            ),
        }
        for metric in VALIDATION_METRICS:
            row[metric] = (
                float(chosen[metric])
                if metric in chosen and pd.notna(chosen[metric])
                else None
            )
        rows.append(row)
    return pd.DataFrame(rows)


def extract_test_metrics(test_metrics: dict[str, Any]) -> dict[str, Any]:
    """Expose saved final-test results without recalculating predictions."""
    selected = test_metrics.get("selected_model_test_metrics")
    baseline = test_metrics.get("majority_baseline_test_metrics")
    if not isinstance(selected, dict) or not isinstance(baseline, dict):
        raise ValueError("Final-test report is missing selected-model or baseline metrics.")
    return {
        "selected": selected,
        "baseline": baseline,
        "classification_report": selected.get("classification_report", {}),
        "confusion_matrix": selected.get("confusion_matrix", []),
        "test_partition_used_for_selection": bool(
            test_metrics.get("test_partition_used_for_selection", True)
        ),
    }


def classification_report_table(test_metrics: dict[str, Any]) -> pd.DataFrame:
    """Convert the stored class-wise report into a display-ready table."""
    extracted = extract_test_metrics(test_metrics)
    report = extracted["classification_report"]
    rows = []
    for label in (*CLASS_ORDER, "macro avg", "weighted avg"):
        values = report.get(label)
        if not isinstance(values, dict):
            continue
        rows.append(
            {
                "class_or_average": label,
                "precision": values.get("precision"),
                "recall": values.get("recall"),
                "f1": values.get("f1-score"),
                "support": values.get("support"),
            }
        )
    return pd.DataFrame(rows)


def confusion_matrix_table(test_metrics: dict[str, Any]) -> pd.DataFrame:
    """Label the saved confusion matrix by actual and predicted source-tone class."""
    matrix = extract_test_metrics(test_metrics)["confusion_matrix"]
    if len(matrix) != len(CLASS_ORDER) or any(
        len(row) != len(CLASS_ORDER) for row in matrix
    ):
        return pd.DataFrame()
    return pd.DataFrame(
        matrix,
        index=[f"Actual · {label}" for label in CLASS_ORDER],
        columns=[f"Predicted · {label}" for label in CLASS_ORDER],
    )


def partition_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    """Summarize frozen chronological split sizes and date bounds."""
    required = {"split", "publication_date"}
    if manifest.empty or not required.issubset(manifest.columns):
        return pd.DataFrame(columns=["split", "rows", "start_date", "end_date"])
    data = manifest.copy()
    data["publication_date"] = pd.to_datetime(
        data["publication_date"],
        format="mixed",
        errors="coerce",
    )
    rows = []
    for split in ("train", "validation", "test"):
        subset = data.loc[data["split"].eq(split)]
        valid_dates = subset["publication_date"].dropna()
        rows.append(
            {
                "split": split.title(),
                "rows": int(len(subset)),
                "start_date": (
                    valid_dates.min().strftime("%Y-%m-%d")
                    if not valid_dates.empty
                    else "Unavailable"
                ),
                "end_date": (
                    valid_dates.max().strftime("%Y-%m-%d")
                    if not valid_dates.empty
                    else "Unavailable"
                ),
            }
        )
    return pd.DataFrame(rows)


def predict_metadata(
    pipeline: TonePredictionPipeline,
    publication_date: Any,
    *,
    themes: str | None = None,
    keywords: str | None = None,
    matched_terms: str | None = None,
) -> dict[str, Any]:
    """Run inference using only date and optional semicolon-separated metadata."""
    record: dict[str, Any] = {"date": publication_date}
    for name, value in (
        ("themes", themes),
        ("keywords", keywords),
        ("matched_terms", matched_terms),
    ):
        if value is not None and value.strip():
            record[name] = value.strip()
    return pipeline.predict(record, top_features=8)[0]
