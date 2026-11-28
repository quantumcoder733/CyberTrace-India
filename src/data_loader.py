"""Loading helpers for the CYBERTRACE INDIA article metadata dataset."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "cybercrime-news-sample.csv"


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the original article metadata CSV without modifying its source file."""
    source_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    return pd.read_csv(source_path, dtype={"article_id": "string"}, low_memory=False)
