"""Query embedding, FAISS top-k retrieval, light keyword re-ranking, and threshold gating."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from src.chatbot import EMBEDDING_MODEL_NAME, SIMILARITY_THRESHOLD, TOP_K
from src.embeddings import encode_query
from src.preprocessing import FAQDocument
from src.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "the",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)


@dataclass
class RetrievedSource:
    """A single retrieved FAQ document with cosine and re-ranking scores."""

    doc: FAQDocument
    cosine_score: float
    keyword_score: float
    combined_score: float


@dataclass
class RetrievalResult:
    """Output of the retrieval and similarity threshold gating stage."""

    query: str
    sources: list[RetrievedSource]
    best_score: float
    passed_threshold: bool
    threshold: float
    top_k: int


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric content tokens excluding common stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1}


def _keyword_overlap(query_tokens: set[str], doc: FAQDocument) -> float:
    """Compute fraction of non-stopword query tokens present in the document."""
    if not query_tokens:
        return 0.0
    doc_tokens = _tokenize(f"{doc.category} {doc.question} {doc.answer}")
    if not doc_tokens:
        return 0.0
    matches = len(query_tokens & doc_tokens)
    return matches / len(query_tokens)


def retrieve(
    query: str,
    vector_store: FAISSVectorStore,
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
    model_name: str = EMBEDDING_MODEL_NAME,
    rerank: bool = True,
) -> RetrievalResult:
    """Retrieve top-k FAQ records for a query and apply the cosine similarity gate.

    The threshold gate strictly evaluates pure cosine similarity (`best_score >= threshold`)
    so keyword overlap never elevates an out-of-dataset query above the gate.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return RetrievalResult(
            query=query,
            sources=[],
            best_score=0.0,
            passed_threshold=False,
            threshold=threshold,
            top_k=top_k,
        )

    query_vec = encode_query(cleaned_query, model_name=model_name)
    candidate_k = min(max(top_k * 2, top_k), len(vector_store.documents)) if rerank else top_k
    raw_hits = vector_store.search(query_vec, top_k=candidate_k)

    query_tokens = _tokenize(cleaned_query)
    scored: list[RetrievedSource] = []
    for doc, cos_score in raw_hits:
        kw_score = _keyword_overlap(query_tokens, doc) if rerank else 0.0
        combined = (0.90 * cos_score + 0.10 * kw_score) if rerank else cos_score
        scored.append(
            RetrievedSource(
                doc=doc,
                cosine_score=cos_score,
                keyword_score=kw_score,
                combined_score=combined,
            )
        )

    if rerank:
        scored.sort(key=lambda item: item.combined_score, reverse=True)

    top_sources = scored[:top_k]
    best_score = max((item.cosine_score for item in top_sources), default=0.0)
    passed = bool(top_sources) and (best_score >= threshold)

    logger.info(
        "Retrieved %d source(s) for query=%r | best_cosine=%.4f | threshold=%.2f | passed=%s",
        len(top_sources),
        cleaned_query[:60],
        best_score,
        threshold,
        passed,
    )
    return RetrievalResult(
        query=cleaned_query,
        sources=top_sources,
        best_score=best_score,
        passed_threshold=passed,
        threshold=threshold,
        top_k=top_k,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    from src.vector_store import load_or_build_vector_store

    store = load_or_build_vector_store()
    sample_queries = [
        "What is the annual tuition fee for B.Tech CSE?",
        "Does the institution help students find jobs?",
        "What is the hostel fee for international students?",
        "Are there scholarships for international students?",
        "What is the weather today in Pune?",
        "How do I apply for a student visa?",
        "When do admissions open and close?",
        "Tell me about campus Wi-Fi speed.",
    ]
    for q in sample_queries:
        res = retrieve(q, store)
        top_ids = [s.doc.row_id for s in res.sources]
        print(
            f"\nQ: {q}\n"
            f"  passed={res.passed_threshold} | best_cosine={res.best_score:.4f} | top_ids={top_ids}"
        )
        if res.sources:
            top = res.sources[0]
            print(f"  top[0]: [#{top.doc.row_id}] {top.doc.question} (cos={top.cosine_score:.4f}, kw={top.keyword_score:.2f})")
