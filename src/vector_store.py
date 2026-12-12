"""FAISS vector index build, persistence, loading, and similarity search."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

from src.chatbot import (
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    TOP_K,
)
from src.embeddings import encode_texts, get_embedding_dimension
from src.preprocessing import FAQDocument

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """Manages a FAISS IndexFlatIP (cosine similarity) and aligned document metadata."""

    def __init__(
        self,
        index: faiss.Index,
        documents: list[FAQDocument],
        dimension: int,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        if index.d != dimension:
            raise ValueError(
                f"FAISS index dimension ({index.d}) does not match expected dimension ({dimension})."
            )
        if index.ntotal != len(documents):
            raise ValueError(
                f"FAISS index vector count ({index.ntotal}) does not match documents ({len(documents)})."
            )
        self.index = index
        self.documents = documents
        self.dimension = dimension
        self.model_name = model_name

    @classmethod
    def build(
        cls,
        documents: list[FAQDocument],
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> "FAISSVectorStore":
        """Embed documents once and construct a normalized FAISS IndexFlatIP store."""
        if not documents:
            raise ValueError("Cannot build FAISS vector store from an empty document list.")

        texts = [doc.text for doc in documents]
        embeddings = encode_texts(texts, model_name=model_name)
        dimension = int(embeddings.shape[1])

        expected_dim = get_embedding_dimension(model_name=model_name)
        if dimension != expected_dim:
            raise ValueError(
                f"Encoded vector dimension ({dimension}) does not match model dimension ({expected_dim})."
            )

        index = faiss.IndexFlatIP(dimension)
        index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
        logger.info(
            "Built FAISS IndexFlatIP with %d vectors (dim=%d, model='%s').",
            index.ntotal,
            dimension,
            model_name,
        )
        return cls(
            index=index,
            documents=list(documents),
            dimension=dimension,
            model_name=model_name,
        )

    def save(
        self,
        index_path: Path | str = FAISS_INDEX_PATH,
        metadata_path: Path | str = METADATA_PATH,
    ) -> None:
        """Persist the FAISS index and document metadata mapping to disk."""
        idx_path = Path(index_path)
        meta_path = Path(metadata_path)
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(idx_path))
        payload = {
            "dimension": self.dimension,
            "model_name": self.model_name,
            "count": len(self.documents),
            "documents": [doc.to_dict() for doc in self.documents],
        }
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

        logger.info("Saved FAISS index to '%s' and metadata to '%s'.", idx_path, meta_path)

    @classmethod
    def load(
        cls,
        index_path: Path | str = FAISS_INDEX_PATH,
        metadata_path: Path | str = METADATA_PATH,
        expected_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> "FAISSVectorStore":
        """Load persisted FAISS index and metadata, verifying dimension and alignment."""
        idx_path = Path(index_path)
        meta_path = Path(metadata_path)
        if not idx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Missing persisted vector store files: index={idx_path}, metadata={meta_path}"
            )

        index = faiss.read_index(str(idx_path))
        with meta_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        saved_model = payload.get("model_name", expected_model_name)
        saved_dim = int(payload["dimension"])
        expected_dim = get_embedding_dimension(model_name=expected_model_name)

        if saved_model != expected_model_name:
            raise ValueError(
                f"Persisted index model '{saved_model}' differs from configured '{expected_model_name}'."
            )
        if index.d != expected_dim or saved_dim != expected_dim:
            raise ValueError(
                f"Index dimension mismatch: index.d={index.d}, meta={saved_dim}, expected={expected_dim}."
            )

        documents = [FAQDocument.from_dict(item) for item in payload["documents"]]
        logger.info(
            "Loaded persisted FAISS index (%d vectors, dim=%d) from '%s'.",
            index.ntotal,
            index.d,
            idx_path,
        )
        return cls(
            index=index,
            documents=documents,
            dimension=expected_dim,
            model_name=expected_model_name,
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = TOP_K,
    ) -> list[tuple[FAQDocument, float]]:
        """Search the FAISS index for the top-k most similar documents."""
        vec = np.asarray(query_vector, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        if vec.shape[1] != self.index.d:
            raise ValueError(
                f"Query embedding dimension ({vec.shape[1]}) does not match FAISS index dimension ({self.index.d})."
            )

        k = max(1, min(int(top_k), len(self.documents)))
        scores, indices = self.index.search(np.ascontiguousarray(vec, dtype=np.float32), k)

        results: list[tuple[FAQDocument, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.documents):
                results.append((self.documents[int(idx)], float(score)))
        return results


def load_or_build_vector_store(
    documents: list[FAQDocument] | None = None,
    index_path: Path | str = FAISS_INDEX_PATH,
    metadata_path: Path | str = METADATA_PATH,
    model_name: str = EMBEDDING_MODEL_NAME,
    force_rebuild: bool = False,
) -> FAISSVectorStore:
    """Load an existing FAISS index if valid, otherwise build and persist a new one."""
    idx_path = Path(index_path)
    meta_path = Path(metadata_path)

    if not force_rebuild and idx_path.exists() and meta_path.exists():
        try:
            store = FAISSVectorStore.load(
                index_path=idx_path,
                metadata_path=meta_path,
                expected_model_name=model_name,
            )
            if documents is None or len(store.documents) == len(documents):
                return store
            logger.info(
                "Persisted index count (%d) differs from dataset (%d); rebuilding.",
                len(store.documents),
                len(documents),
            )
        except Exception as exc:
            logger.warning("Could not reuse persisted index (%s); rebuilding.", exc)

    if documents is None:
        from src.chatbot import DATA_PATH
        from src.data_loader import load_dataset
        from src.preprocessing import preprocess_dataframe

        df, _ = load_dataset(DATA_PATH)
        documents = preprocess_dataframe(df)

    store = FAISSVectorStore.build(documents=documents, model_name=model_name)
    store.save(index_path=idx_path, metadata_path=meta_path)
    return store


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    from src.chatbot import DATA_PATH
    from src.data_loader import load_dataset
    from src.embeddings import encode_query
    from src.preprocessing import preprocess_dataframe

    faq_df, _ = load_dataset(DATA_PATH)
    docs = preprocess_dataframe(faq_df)
    built_store = load_or_build_vector_store(docs, force_rebuild=True)
    reloaded_store = FAISSVectorStore.load()

    q_vec = encode_query("What is the NAAC accreditation grade?")
    hits = reloaded_store.search(q_vec, top_k=3)
    print(f"Loaded index vectors: {reloaded_store.index.ntotal}, dim: {reloaded_store.dimension}")
    for doc, score in hits:
        print(f"  [ID #{doc.row_id} | {doc.category} | score={score:.4f}] {doc.question}")
