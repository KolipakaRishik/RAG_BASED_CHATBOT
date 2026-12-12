"""Document preprocessing and optional chunking for FAQ records."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.chatbot import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS

logger = logging.getLogger(__name__)


@dataclass
class FAQDocument:
    """A single preprocessed FAQ document ready for embedding and indexing."""

    doc_id: str
    row_id: str
    category: str
    question: str
    answer: str
    text: str
    chunk_index: int = 0
    total_chunks: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize document metadata and text for persistence."""
        return {
            "doc_id": self.doc_id,
            "row_id": self.row_id,
            "category": self.category,
            "question": self.question,
            "answer": self.answer,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FAQDocument":
        """Reconstruct an FAQDocument from a persisted dictionary."""
        return cls(
            doc_id=str(payload["doc_id"]),
            row_id=str(payload["row_id"]),
            category=str(payload["category"]),
            question=str(payload["question"]),
            answer=str(payload["answer"]),
            text=str(payload["text"]),
            chunk_index=int(payload.get("chunk_index", 0)),
            total_chunks=int(payload.get("total_chunks", 1)),
        )


def _split_long_answer(
    answer: str,
    max_answer_chars: int,
    overlap_chars: int,
) -> list[str]:
    """Split an unusually long answer into overlapping sentence/word-aware chunks."""
    if len(answer) <= max_answer_chars:
        return [answer]

    sentences = re.split(r"(?<=[.!?])\s+", answer)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_answer_chars:
            # Hard-split oversized single sentences on word boundaries
            words = sentence.split()
            for word in words:
                candidate = f"{current} {word}".strip() if current else word
                if len(candidate) <= max_answer_chars:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = word
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_answer_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
                # Snap tail to word boundary
                if " " in tail:
                    tail = tail.split(" ", 1)[1]
                current = f"{tail} {sentence}".strip() if tail else sentence
            else:
                current = sentence

    if current:
        chunks.append(current)
    return chunks or [answer]


def preprocess_dataframe(
    df: pd.DataFrame,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[FAQDocument]:
    """Convert cleaned FAQ rows into structured Question/Answer documents.

    By default one FAQ row maps to one document. Rows exceeding `max_chars`
    are split into overlapping chunks while preserving the question prefix,
    source `row_id`, and `category` metadata.
    """
    documents: list[FAQDocument] = []
    chunked_rows = 0

    for _, row in df.iterrows():
        row_id = str(row["id"]).strip()
        category = str(row["category"]).strip()
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()

        full_text = f"Question: {question}\nAnswer: {answer}"
        if len(full_text) <= max_chars:
            documents.append(
                FAQDocument(
                    doc_id=row_id,
                    row_id=row_id,
                    category=category,
                    question=question,
                    answer=answer,
                    text=full_text,
                    chunk_index=0,
                    total_chunks=1,
                )
            )
            continue

        prefix = f"Question: {question}\nAnswer: "
        available_chars = max(200, max_chars - len(prefix))
        answer_chunks = _split_long_answer(
            answer,
            max_answer_chars=available_chars,
            overlap_chars=overlap_chars,
        )
        chunked_rows += 1
        total_chunks = len(answer_chunks)
        for idx, chunk_answer in enumerate(answer_chunks):
            documents.append(
                FAQDocument(
                    doc_id=f"{row_id}_c{idx}" if total_chunks > 1 else row_id,
                    row_id=row_id,
                    category=category,
                    question=question,
                    answer=chunk_answer,
                    text=f"{prefix}{chunk_answer}",
                    chunk_index=idx,
                    total_chunks=total_chunks,
                )
            )

    logger.info(
        "Preprocessed %d rows into %d document(s) (chunked_rows=%d).",
        len(df),
        len(documents),
        chunked_rows,
    )
    return documents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    from src.chatbot import DATA_PATH
    from src.data_loader import load_dataset

    faq_df, _ = load_dataset(DATA_PATH)
    docs = preprocess_dataframe(faq_df)
    print(f"Total documents: {len(docs)}")
    print("Sample document[0]:")
    print(docs[0].to_dict())
