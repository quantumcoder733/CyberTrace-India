"""Article-tag frequencies and constrained word-frequency analysis."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.eda._common import (
    article_keys,
    category_frequency,
    multi_value_frequency,
    safe_stem,
    write_table,
)
from src.eda.visualization import plot_frequency


TAG_COLUMNS = ("themes", "keywords", "organisations", "places", "matched_terms")
STOP_WORDS = {
    "about", "after", "against", "also", "and", "are", "for", "from", "how",
    "into", "its", "more", "not", "of", "on", "or", "the", "their", "this",
    "through", "to", "under", "using", "with", "without", "your",
}


def _word_frequency(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [column for column in columns if column in data]
    if not available:
        return pd.DataFrame(columns=["word", "article_count"])
    records = pd.DataFrame({"record_key": article_keys(data)})
    records["text"] = data[available].astype("string").fillna("").agg(" ".join, axis=1)
    records["word"] = records["text"].str.lower().str.findall(r"[a-z][a-z0-9'-]{1,}")
    records = records[["record_key", "word"]].explode("word")
    records = records.loc[
        records["word"].notna()
        & ~records["word"].isin(STOP_WORDS)
        & records["word"].str.fullmatch(r"\d+").eq(False)
    ]
    records = records.drop_duplicates(["record_key", "word"])
    return (
        records.groupby("word", as_index=False)["record_key"]
        .nunique()
        .rename(columns={"record_key": "article_count"})
        .sort_values(["article_count", "word"], ascending=[False, True])
        .reset_index(drop=True)
    )


def analyze_text(
    data: pd.DataFrame,
    dataset_name: str,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, Any]:
    """Analyze semicolon-delimited tags and tone; do not infer article text."""
    table_root = Path(tables_dir)
    figure_root = Path(figures_dir)
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    prefix = safe_stem(dataset_name)

    tag_tables = {
        column: multi_value_frequency(data, column)
        for column in TAG_COLUMNS
        if column in data.columns
    }
    for column, table in tag_tables.items():
        write_table(table, table_root / f"{prefix}_{column}_article_frequency.csv")
        plot_frequency(
            table,
            "value",
            "article_count",
            figure_root / f"{prefix}_{column}_top.png",
            f"{dataset_name}: top {column} tags by unique article count",
        )

    word_columns = [column for column in ("themes", "keywords", "matched_terms") if column in data]
    words = _word_frequency(data, word_columns)
    write_table(words, table_root / f"{prefix}_tag_word_frequency.csv")
    plot_frequency(
        words,
        "word",
        "article_count",
        figure_root / f"{prefix}_tag_word_top.png",
        f"{dataset_name}: frequent words in theme/keyword tags",
    )

    tone_tables: dict[str, pd.DataFrame] = {}
    for column in ("tone", "tone_label"):
        if column not in data:
            continue
        frequencies = category_frequency(data, column).rename(
            columns={"value": "label", "article_count": "unique_articles"}
        )
        denominator = int(frequencies["unique_articles"].sum())
        frequencies["share_of_labeled_articles_pct"] = (
            frequencies["unique_articles"] / denominator * 100 if denominator else 0.0
        )
        tone_tables[column] = frequencies
        write_table(frequencies, table_root / f"{prefix}_{column}_tone_frequency.csv")

    has_title = any(column in data.columns for column in ("title", "article_title"))
    has_body = any(column in data.columns for column in ("body", "article_text", "content"))
    return {
        "tag_frequencies": tag_tables,
        "tag_word_frequency": words,
        "tone_frequencies": tone_tables,
        "title_keyword_analysis_available": has_title,
        "article_body_analysis_available": has_body,
        "text_scope_note": (
            "No article title or body/text column exists in the inspected primary schema. "
            "Word frequencies therefore describe supplied theme/keyword/matched-term tags, "
            "not article prose."
            if not (has_title or has_body)
            else "Text analysis is limited to the exact title/body fields present in this table."
        ),
        "unique_records": int(article_keys(data).nunique()),
    }
