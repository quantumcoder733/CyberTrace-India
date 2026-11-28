"""Monitoring interface for the saved weak-label source-tone experiment."""

import json
from ast import literal_eval
from datetime import date
from html import escape
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.components import (
    metric_card,
    page_header,
    section_heading,
    source_note,
    style_plotly_figure,
)
from src.dashboard.config import COLORS
from src.dashboard.ml_service import (
    VALIDATION_METRICS,
    classification_report_table,
    confusion_matrix_table,
    extract_test_metrics,
    load_ml_experiment_artifacts,
    load_tone_prediction_pipeline,
    model_comparison_table,
    model_display_name,
    partition_summary,
    predict_metadata,
)
from src.models.evaluator import CLASS_ORDER


def _header() -> None:
    page_header(
        "MODEL MONITORING · SAVED EXPERIMENT",
        "Machine Learning Experiment",
        "Review the saved chronological source-tone metadata experiment, its held-out "
        "evaluation, and the unchanged inference pipeline. This is not a cybercrime or "
        "fraud prediction system.",
    )


def _metric_value(value: Any, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{float(value):.{digits}f}"


def _load_artifacts() -> dict[str, Any] | None:
    try:
        return load_ml_experiment_artifacts()
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        ValueError,
        TypeError,
        pd.errors.ParserError,
    ) as error:
        st.error(f"Saved ML experiment artifacts could not be loaded: {escape(str(error))}")
        return None


def _render_limitations() -> None:
    st.error(
        "Interpretation limits: the target is a coarse source-supplied tone label; "
        "article title/body text is unavailable; the neutral class has weak test performance; "
        "test accuracy is below the majority-class baseline. This experiment is not a fraud "
        "detector and does not predict actual cybercrime incidents."
    )
    st.warning(
        "The model reproduces source metadata from dates and optional tags. Its labels are "
        "weak supervision, not validated sentiment analysis."
    )


def _render_experiment_overview(artifacts: dict[str, Any]) -> None:
    metadata = artifacts["selected_metadata"]
    feature_metadata = artifacts["feature_metadata"]
    metrics = extract_test_metrics(artifacts["test_metrics"])
    partitions = partition_summary(artifacts["manifest"])
    selected_algorithm = str(metadata.get("selected_algorithm", "Unavailable"))
    feature_count = feature_metadata.get("matrix_shape", [None, None])
    feature_count = feature_count[1] if len(feature_count) > 1 else "Unavailable"
    selected_params = metadata.get("selected_parameters", {})
    param_text = ", ".join(
        f"{key}={value}" for key, value in selected_params.items()
    ) or "Saved configuration"

    section_heading(
        "EXPERIMENT OVERVIEW",
        "A chronological weak-label reproduction task",
        "This model estimates the source-provided coarse tone field from article metadata; "
        "the training target is not a verified incident outcome.",
    )
    st.caption(
        f"Purpose: {feature_metadata.get('task', 'Not stated in the saved metadata')}"
    )
    columns = st.columns(4, gap="medium")
    overview = (
        ("Selected model", model_display_name(selected_algorithm), param_text),
        ("Target variable", str(feature_metadata.get("target_column", "Unavailable")), "Source-supplied label"),
        ("Feature count", f"{feature_count:,}" if isinstance(feature_count, int) else str(feature_count), "Fixed saved feature matrix"),
        ("Test macro F1", _metric_value(metrics["selected"].get("macro_f1")), "Final held-out partition"),
    )
    for column, (label, value, context) in zip(columns, overview):
        with column:
            metric_card(label, value, context)

    st.markdown("**Frozen chronological partitions**")
    st.dataframe(partitions, width="stretch", hide_index=True)
    split_counts = feature_metadata.get("split_counts", {})
    class_rows = []
    for split_name in ("train", "validation", "test"):
        detail = split_counts.get(split_name, {})
        class_counts = detail.get("class_counts", {})
        if class_counts:
            class_rows.append(
                {
                    "split": split_name.title(),
                    "rows": detail.get("rows"),
                    **{str(label): count for label, count in class_counts.items()},
                }
            )
    if class_rows:
        st.markdown("**Source-label distribution by split**")
        st.dataframe(pd.DataFrame(class_rows), width="stretch", hide_index=True)
        st.caption(
            "The neutral class is rare in each split. The saved experiment uses a "
            "chronological train/validation/test strategy, not a random split."
        )
    with st.expander("Saved split and model-selection metadata"):
        st.json(
            {
                "split_rules": feature_metadata.get("split_rules"),
                "selection_metric": metadata.get("selection_metric"),
                "test_used_for_model_selection": metadata.get(
                    "test_used_for_model_selection"
                ),
                "saved_model_reproduces_test_predictions": metadata.get(
                    "saved_model_reproduces_test_predictions"
                ),
            }
        )
    source_note(
        "Source: saved Phase 06/07 feature manifest, model metadata, and experiment reports. "
        "The original training run and test predictions are not rerun by this dashboard."
    )


def _render_model_comparison(artifacts: dict[str, Any]) -> None:
    section_heading(
        "MODEL COMPARISON",
        "Validation results across candidate algorithms",
        "Each algorithm is represented by its saved best validation configuration. "
        "The test partition was held out from model selection.",
    )
    comparison = model_comparison_table(artifacts["comparison"])
    if comparison.empty:
        st.info("The saved comparison report has no supported model rows.")
        return
    metric_columns = [column for column in VALIDATION_METRICS if column in comparison]
    long = comparison.melt(
        id_vars=["model", "selected_for_test"],
        value_vars=metric_columns,
        var_name="metric",
        value_name="score",
    )
    long["metric"] = long["metric"].map(VALIDATION_METRICS)
    figure = px.bar(
        long,
        x="model",
        y="score",
        color="metric",
        barmode="group",
        hover_data={"selected_for_test": True, "score": ":.4f"},
        color_discrete_sequence=[
            COLORS["blue"],
            COLORS["cyan"],
            COLORS["amber"],
            COLORS["red"],
        ],
        labels={"score": "Validation score", "model": "Algorithm", "metric": "Metric"},
    )
    figure.update_yaxes(range=[0, 1])
    figure.update_xaxes(tickangle=-20)
    st.plotly_chart(
        style_plotly_figure(figure, title="Saved validation model comparison"),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
    )
    display = comparison.rename(
        columns={
            "selected_for_test": "Selected model",
            **{name: f"Validation {label}" for name, label in VALIDATION_METRICS.items()},
        }
    )
    st.dataframe(display, width="stretch", hide_index=True)
    selected_rows = comparison.loc[comparison["selected_for_test"]]
    if not selected_rows.empty:
        st.caption(
            "Selected for the final test evaluation: "
            + ", ".join(selected_rows["model"].astype(str))
            + "."
        )


def _render_test_evaluation(artifacts: dict[str, Any]) -> None:
    section_heading(
        "HELD-OUT EVALUATION",
        "Test performance and class-wise errors",
        "Values below are read from the saved final-test evaluation; predictions are not "
        "recomputed or changed.",
    )
    extracted = extract_test_metrics(artifacts["test_metrics"])
    selected = extracted["selected"]
    baseline = extracted["baseline"]
    metric_names = (
        ("Accuracy", "accuracy"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Macro F1", "macro_f1"),
        ("Weighted F1", "weighted_f1"),
    )
    columns = st.columns(4, gap="medium")
    for column, (label, key) in zip(columns, metric_names):
        baseline_value = baseline.get(key)
        context = f"Majority baseline {_metric_value(baseline_value)}"
        with column:
            metric_card(label, _metric_value(selected.get(key)), context)
    if (
        selected.get("accuracy") is not None
        and baseline.get("accuracy") is not None
        and float(selected["accuracy"]) < float(baseline["accuracy"])
    ):
        st.warning(
            f"Selected-model test accuracy ({float(selected['accuracy']):.3f}) is below "
            f"the majority-class baseline ({float(baseline['accuracy']):.3f}). "
            "Accuracy alone is therefore not evidence of useful minority-class performance."
        )

    report = classification_report_table(artifacts["test_metrics"])
    if report.empty:
        st.info("No class-wise classification report is available.")
    else:
        classes = report.loc[report["class_or_average"].isin(CLASS_ORDER)]
        left, right = st.columns((1.1, 0.9), gap="large")
        with left:
            st.markdown("**Precision, recall, and F1 by class**")
            figure = px.bar(
                classes.melt(
                    id_vars="class_or_average",
                    value_vars=["precision", "recall", "f1"],
                    var_name="metric",
                    value_name="score",
                ),
                x="class_or_average",
                y="score",
                color="metric",
                barmode="group",
                color_discrete_sequence=[
                    COLORS["blue"],
                    COLORS["cyan"],
                    COLORS["amber"],
                ],
                labels={
                    "class_or_average": "Source-supplied class",
                    "score": "Test score",
                    "metric": "Metric",
                },
            )
            figure.update_yaxes(range=[0, 1])
            st.plotly_chart(
                style_plotly_figure(figure, title="Test class-wise metrics"),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
        with right:
            st.markdown("**Classification report**")
            st.dataframe(
                report.style.format(
                    {
                        "precision": "{:.3f}",
                        "recall": "{:.3f}",
                        "f1": "{:.3f}",
                        "support": "{:,.0f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    matrix = confusion_matrix_table(artifacts["test_metrics"])
    if matrix.empty:
        st.info("The saved confusion matrix is unavailable or has an unexpected shape.")
    else:
        figure = go.Figure(
            go.Heatmap(
                z=matrix.to_numpy(),
                x=CLASS_ORDER,
                y=CLASS_ORDER,
                colorscale=[[0, COLORS["surface"]], [1, COLORS["blue"]]],
                text=matrix.to_numpy(),
                texttemplate="%{text}",
                colorbar={"title": "Rows"},
                hovertemplate=(
                    "Actual: %{y}<br>Predicted: %{x}<br>Rows: %{z:,}<extra></extra>"
                ),
            )
        )
        st.plotly_chart(
            style_plotly_figure(figure, title="Saved test confusion matrix"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
        st.caption(
            "Rows are actual source labels; columns are predicted source labels. "
            "The neutral class has only 37 held-out examples."
        )


def _parse_feature_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = literal_eval(value)
        except (ValueError, SyntaxError):
            return []
    if not isinstance(parsed, list):
        return []
    return [
        item
        for item in parsed
        if isinstance(item, dict)
        and "feature" in item
        and "contribution" in item
    ]


def _render_explainability(artifacts: dict[str, Any]) -> None:
    section_heading(
        "EXPLAINABILITY",
        "Saved coefficients and held-out examples",
        "Global coefficients and local contribution examples describe model associations "
        "with the source-supplied labels; they are not causal explanations.",
    )
    rankings = artifacts["coefficient_rankings"]
    if rankings.empty or not {"class", "direction", "feature", "coefficient"}.issubset(rankings):
        st.info("Saved coefficient rankings are unavailable or have an unsupported schema.")
    else:
        left, right = st.columns((0.55, 1.45), gap="large")
        with left:
            class_name = st.selectbox(
                "Source-tone class",
                options=CLASS_ORDER,
                key="ml_coefficient_class",
            )
            direction = st.radio(
                "Association direction",
                options=("positive", "negative"),
                horizontal=True,
                key="ml_coefficient_direction",
            )
        selected = rankings.loc[
            rankings["class"].astype(str).eq(class_name)
            & rankings["direction"].astype(str).str.casefold().eq(direction)
        ].sort_values("rank", kind="stable").head(20)
        with right:
            if selected.empty:
                st.info("No ranked coefficients are available for this class and direction.")
            else:
                figure = px.bar(
                    selected.sort_values("coefficient"),
                    x="coefficient",
                    y="feature",
                    orientation="h",
                    color_discrete_sequence=[
                        COLORS["cyan"] if direction == "positive" else COLORS["amber"]
                    ],
                    hover_data={"rank": True, "coefficient": ":.4f"},
                    labels={"coefficient": "LinearSVC coefficient", "feature": "Feature"},
                )
                st.plotly_chart(
                    style_plotly_figure(
                        figure,
                        title=f"Strongest {direction} coefficients · {class_name}",
                    ),
                    width="stretch",
                    config={"displaylogo": False, "responsive": True},
                )
                st.dataframe(selected, width="stretch", hide_index=True)

    coefficients = artifacts["coefficients"]
    if {"class", "feature", "coefficient", "absolute_coefficient"}.issubset(
        coefficients.columns
    ):
        feature_rank = (
            coefficients.groupby("feature", as_index=False)["absolute_coefficient"]
            .max()
            .nlargest(18, "absolute_coefficient")
        )
        comparison = coefficients.loc[
            coefficients["feature"].isin(feature_rank["feature"])
        ].pivot(index="feature", columns="class", values="coefficient")
        comparison = comparison.reindex(feature_rank["feature"])
        if not comparison.empty:
            figure = go.Figure(
                go.Heatmap(
                    z=comparison.to_numpy(),
                    x=comparison.columns.astype(str),
                    y=comparison.index.astype(str),
                    colorscale="RdBu",
                    reversescale=True,
                    zmid=0,
                    colorbar={"title": "Coefficient"},
                    hovertemplate="%{y}<br>Class: %{x}<br>Coefficient: %{z:.4f}<extra></extra>",
                )
            )
            st.plotly_chart(
                style_plotly_figure(
                    figure,
                    title="Coefficient comparison across source-tone classes",
                ),
                width="stretch",
                config={"displaylogo": False, "responsive": True},
            )
            st.caption(
                "Features are selected from the saved coefficient artifact by maximum "
                "absolute coefficient across classes; values are model weights, not causal effects."
            )

    examples = artifacts["test_explanations"]
    expected = {"date", "actual_tone", "predicted_tone"}
    if examples.empty or not expected.issubset(examples.columns):
        st.info("Saved held-out explanation examples are unavailable.")
        return
    st.markdown("**Actual held-out prediction explanations**")
    labels = [
        f"Example {index + 1} · {row['date']} · "
        f"{row['actual_tone']} → {row['predicted_tone']}"
        for index, (_, row) in enumerate(examples.iterrows())
    ]
    index = st.selectbox(
        "Saved test example",
        options=list(range(len(examples))),
        format_func=lambda value: labels[value],
        key="ml_saved_test_example",
    )
    example = examples.iloc[index]
    details = {
        "publication_date": str(example["date"]),
        "actual_source_tone": str(example["actual_tone"]),
        "predicted_source_tone": str(example["predicted_tone"]),
        "themes": example.get("themes"),
        "keywords": example.get("keywords"),
        "matched_terms": example.get("matched_terms"),
    }
    st.dataframe(pd.DataFrame([details]), width="stretch", hide_index=True)
    contributions = []
    for field, label in (
        ("supporting_features", "Supports predicted class"),
        ("opposing_features", "Opposes predicted class"),
    ):
        for item in _parse_feature_list(example.get(field)):
            contributions.append(
                {
                    "feature": str(item["feature"]),
                    "contribution": float(item["contribution"]),
                    "role": label,
                }
            )
    if contributions:
        contribution_data = pd.DataFrame(contributions).sort_values(
            "contribution",
            ascending=True,
        )
        figure = px.bar(
            contribution_data,
            x="contribution",
            y="feature",
            color="role",
            orientation="h",
            color_discrete_map={
                "Supports predicted class": COLORS["cyan"],
                "Opposes predicted class": COLORS["amber"],
            },
            labels={"contribution": "Saved feature contribution", "feature": "Feature"},
        )
        st.plotly_chart(
            style_plotly_figure(
                figure,
                title="Saved local contribution example · held-out test record",
            ),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
    else:
        st.caption("The saved example has no parseable local contribution details.")
    st.caption(
        "These examples and contributions are read from the saved held-out explanation file; "
        "the dashboard does not recompute or alter test predictions."
    )


def _render_prediction_interface(artifacts: dict[str, Any]) -> None:
    section_heading(
        "INTERACTIVE INFERENCE",
        "Predict a source-supplied tone label from metadata",
        "Use an article date and optional semicolon-separated themes, keywords, or matched "
        "terms. Article title and body text are not accepted by this saved pipeline.",
    )
    try:
        pipeline = load_tone_prediction_pipeline()
    except (OSError, ValueError, TypeError) as error:
        st.error(f"Saved inference pipeline could not be loaded: {escape(str(error))}")
        return

    manifest_dates = pd.to_datetime(
        artifacts["manifest"].get("publication_date", pd.Series(dtype="object")),
        format="mixed",
        errors="coerce",
    ).dropna()
    observed_min = manifest_dates.min().date() if not manifest_dates.empty else None
    observed_max = manifest_dates.max().date() if not manifest_dates.empty else None
    default_date = observed_max or date.today()
    with st.form("ml_prediction_form"):
        publication_date = st.date_input(
            "Article date",
            value=default_date,
            key="ml_prediction_date",
        )
        themes = st.text_area(
            "Themes · optional, semicolon-separated",
            placeholder="online fraud; phishing",
            key="ml_prediction_themes",
        )
        keywords = st.text_area(
            "Keywords · optional, semicolon-separated",
            placeholder="digital payment; account security",
            key="ml_prediction_keywords",
        )
        matched_terms = st.text_area(
            "Matched terms · optional, semicolon-separated",
            placeholder="fraud; complaint",
            key="ml_prediction_matched_terms",
        )
        submitted = st.form_submit_button("Run saved pipeline", type="primary")

    if not submitted:
        st.caption(
            f"Prediction output appears only after submission. Observed experiment dates: "
            f"{observed_min or 'unavailable'} to {observed_max or 'unavailable'}."
        )
        return
    if observed_min and observed_max and not observed_min <= publication_date <= observed_max:
        st.warning(
            "The supplied date is outside the experiment's observed date range; "
            "this is an out-of-period metadata input."
        )
    try:
        result = predict_metadata(
            pipeline,
            publication_date,
            themes=themes,
            keywords=keywords,
            matched_terms=matched_terms,
        )
    except (ValueError, TypeError) as error:
        st.error(f"Prediction input is invalid: {escape(str(error))}")
        return

    metric_card(
        "Predicted source-supplied tone",
        str(result["predicted_source_tone"]).title(),
        "Metadata label reproduction · not a verified sentiment assessment",
    )
    scores = pd.DataFrame(
        [
            {"class": label, "decision_margin": score}
            for label, score in result["decision_scores"].items()
        ]
    )
    figure = px.bar(
        scores,
        x="class",
        y="decision_margin",
        color_discrete_sequence=[COLORS["blue"], COLORS["cyan"], COLORS["amber"]],
        labels={"class": "Source-supplied class", "decision_margin": "Raw decision margin"},
    )
    st.plotly_chart(
        style_plotly_figure(figure, title="LinearSVC class decision scores"),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
    )
    st.warning(
        "Decision scores are uncalibrated margins, not probabilities or confidence percentages."
    )
    contributions = [
        {
            "feature": item["feature"],
            "contribution": item["contribution"],
            "role": "Supports predicted class",
        }
        for item in result["supporting_features"]
    ] + [
        {
            "feature": item["feature"],
            "contribution": item["contribution"],
            "role": "Opposes predicted class",
        }
        for item in result["opposing_features"]
    ]
    if contributions:
        contribution_data = pd.DataFrame(contributions).sort_values(
            "contribution",
            ascending=True,
        )
        figure = px.bar(
            contribution_data,
            x="contribution",
            y="feature",
            color="role",
            orientation="h",
            color_discrete_map={
                "Supports predicted class": COLORS["cyan"],
                "Opposes predicted class": COLORS["amber"],
            },
            labels={"contribution": "Feature contribution", "feature": "Metadata feature"},
        )
        st.plotly_chart(
            style_plotly_figure(figure, title="Local metadata feature contributions"),
            width="stretch",
            config={"displaylogo": False, "responsive": True},
        )
    st.caption(result["model_limitation"])


def render_machine_learning() -> None:
    """Render experiment artifacts, evaluation, explainability, and saved inference."""
    _header()
    _render_limitations()
    artifacts = _load_artifacts()
    if artifacts is None:
        return
    _render_experiment_overview(artifacts)
    _render_model_comparison(artifacts)
    _render_test_evaluation(artifacts)
    _render_explainability(artifacts)
    _render_prediction_interface(artifacts)
