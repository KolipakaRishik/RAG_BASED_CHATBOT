"""Cached SentenceTransformer embedding model and L2-normalized encoding."""

from __future__ import annotations

import logging
import threading
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from src.chatbot import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def _resolve_model_dim(model: SentenceTransformer) -> int | None:
    """Safely read embedding dimension across sentence-transformers versions."""
    if hasattr(model, "get_embedding_dimension"):
        return model.get_embedding_dimension()
    return model.get_sentence_embedding_dimension()


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model once per model name."""
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(model_name)
        if model is None:
            logger.info("Loading embedding model '%s'...", model_name)
            try:
                model = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                model = SentenceTransformer(model_name)
            _MODEL_CACHE[model_name] = model
            logger.info(
                "Loaded embedding model '%s' (dim=%s).",
                model_name,
                _resolve_model_dim(model),
            )
        return model


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 numpy array safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def encode_texts(
    texts: Sequence[str],
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode a sequence of documents into L2-normalized float32 embeddings."""
    if not texts:
        dim = get_embedding_dimension(model_name=model_name)
        return np.empty((0, dim), dtype=np.float32)

    model = get_embedding_model(model_name=model_name)
    raw = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return _l2_normalize(raw)


def encode_query(
    query: str,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """Encode a single user query using the same model and normalization."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Cannot embed an empty query.")
    return encode_texts([cleaned], model_name=model_name, batch_size=1)


def get_embedding_dimension(model_name: str = EMBEDDING_MODEL_NAME) -> int:
    """Return the vector dimension produced by the configured embedding model."""
    model = get_embedding_model(model_name=model_name)
    dim = _resolve_model_dim(model)
    if dim is None:
        raise RuntimeError(f"Could not determine embedding dimension for '{model_name}'.")
    return int(dim)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    sample_docs = [
        "Question: What is the B.Tech CSE tuition fee?\nAnswer: INR 1,65,000 per year.",
        "Question: Does the campus have Wi-Fi?\nAnswer: Yes, 1 Gbps dual-band Wi-Fi.",
    ]
    doc_vecs = encode_texts(sample_docs)
    q_vec = encode_query("How much does Computer Science B.Tech cost?")
    sims = (q_vec @ doc_vecs.T)[0]
    print(f"Embedding shape: {doc_vecs.shape}, dtype: {doc_vecs.dtype}")
    print(f"Vector norms: {np.linalg.norm(doc_vecs, axis=1)}")
    print(f"Cosine similarities to query: {sims}")
