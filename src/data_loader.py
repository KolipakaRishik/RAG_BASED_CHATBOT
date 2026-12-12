"""Dataset loading and cleaning utilities for CSV and JSON FAQ datasets."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Union

import pandas as pd

from src.chatbot import DATA_PATH

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("question", "answer")


@dataclass
class CleaningStats:
    """Summary of dataset loading and cleaning operations."""

    raw_rows: int
    clean_rows: int
    removed_missing: int
    removed_duplicates: int
    total_removed: int
    categories: list[str]
    source_name: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize cleaning statistics to a dictionary."""
        return {
            "raw_rows": self.raw_rows,
            "clean_rows": self.clean_rows,
            "removed_missing": self.removed_missing,
            "removed_duplicates": self.removed_duplicates,
            "total_removed": self.total_removed,
            "categories": self.categories,
            "source_name": self.source_name,
        }


def _clean_text(value: Any) -> str:
    """Strip outer whitespace and collapse internal spaces without altering meaning."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def _read_raw_dataframe(
    source: Union[str, Path, IO[bytes], IO[str]],
    file_type: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Read raw CSV or JSON data into a Pandas DataFrame."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        suffix = (file_type or path.suffix).lower().lstrip(".")
        source_name = path.name
        if suffix == "csv":
            df = pd.read_csv(path, dtype=str, keep_default_na=True)
        elif suffix == "json":
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            df = _json_to_dataframe(payload)
        else:
            raise ValueError(f"Unsupported dataset format '.{suffix}'. Expected CSV or JSON.")
        return df, source_name

    # File-like object (e.g., Streamlit UploadedFile)
    source_name = getattr(source, "name", "uploaded_dataset")
    inferred_ext = Path(source_name).suffix.lower().lstrip(".") if source_name else ""
    suffix = (file_type or inferred_ext).lower().lstrip(".")
    if hasattr(source, "seek"):
        source.seek(0)
    if suffix == "csv":
        df = pd.read_csv(source, dtype=str, keep_default_na=True)
    elif suffix == "json":
        payload = json.load(source)
        df = _json_to_dataframe(payload)
    else:
        raise ValueError(f"Unsupported uploaded format '.{suffix}'. Expected CSV or JSON.")
    return df, source_name


def _json_to_dataframe(payload: Any) -> pd.DataFrame:
    """Normalize JSON payloads (list of dicts or wrapper dict) into a DataFrame."""
    if isinstance(payload, list):
        return pd.DataFrame(payload, dtype=str)
    if isinstance(payload, dict):
        for key in ("data", "records", "faqs", "items", "rows"):
            if key in payload and isinstance(payload[key], list):
                return pd.DataFrame(payload[key], dtype=str)
        return pd.DataFrame([payload], dtype=str)
    raise ValueError("JSON dataset must be a list of objects or contain a records list.")


def load_dataset(
    source: Union[str, Path, IO[bytes], IO[str]] = DATA_PATH,
    file_type: str | None = None,
) -> tuple[pd.DataFrame, CleaningStats]:
    """Load and clean an FAQ dataset from CSV or JSON.

    Removes rows with missing/blank questions or answers, deduplicates identical
    entries, trims extraneous whitespace while keeping original text accurate,
    and logs removal counts.
    """
    raw_df, source_name = _read_raw_dataframe(source, file_type=file_type)
    raw_rows = len(raw_df)

    # Normalize column names to lowercase stripped strings
    raw_df.columns = [str(col).strip().lower() for col in raw_df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required column(s): {', '.join(missing_cols)}. "
            f"Found columns: {list(raw_df.columns)}"
        )

    df = raw_df.copy()

    # Clean text columns while preserving exact original wording
    df["question"] = df["question"].apply(_clean_text)
    df["answer"] = df["answer"].apply(_clean_text)

    if "category" in df.columns:
        df["category"] = df["category"].apply(_clean_text)
        df.loc[df["category"] == "", "category"] = "General"
    else:
        df["category"] = "General"

    # Drop rows with missing or empty question/answer
    valid_mask = (df["question"] != "") & (df["answer"] != "")
    removed_missing = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    # Deduplicate by normalized (question, answer) and normalized question
    df["_q_norm"] = df["question"].str.lower()
    df["_a_norm"] = df["answer"].str.lower()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_q_norm", "_a_norm"], keep="first")
    df = df.drop_duplicates(subset=["_q_norm"], keep="first")
    removed_duplicates = before_dedup - len(df)
    df = df.drop(columns=["_q_norm", "_a_norm"]).reset_index(drop=True)

    # Normalize IDs: keep valid numeric/string IDs if present and unique, else assign 1..N
    if "id" in df.columns:
        df["id"] = df["id"].apply(_clean_text)
        has_blank_id = (df["id"] == "").any()
        has_dup_id = df["id"].duplicated().any()
        if has_blank_id or has_dup_id:
            df["id"] = [str(i) for i in range(1, len(df) + 1)]
    else:
        df["id"] = [str(i) for i in range(1, len(df) + 1)]

    df = df[["id", "category", "question", "answer"]].reset_index(drop=True)

    clean_rows = len(df)
    total_removed = raw_rows - clean_rows
    categories = sorted(df["category"].unique().tolist())

    stats = CleaningStats(
        raw_rows=raw_rows,
        clean_rows=clean_rows,
        removed_missing=removed_missing,
        removed_duplicates=removed_duplicates,
        total_removed=total_removed,
        categories=categories,
        source_name=source_name,
    )

    logger.info(
        "Loaded dataset '%s': raw=%d, clean=%d, removed_missing=%d, removed_duplicates=%d, total_removed=%d",
        source_name,
        raw_rows,
        clean_rows,
        removed_missing,
        removed_duplicates,
        total_removed,
    )
    return df, stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    cleaned_df, load_stats = load_dataset(DATA_PATH)
    print("Cleaning stats:", load_stats.to_dict())
    print("\nCategory counts:")
    print(cleaned_df["category"].value_counts().to_string())
    print("\nSample rows:")
    print(cleaned_df.head(3).to_string(index=False))
