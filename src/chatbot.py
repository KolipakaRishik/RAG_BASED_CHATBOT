"""Central configuration, RAG orchestration, and evaluation runner for the College FAQ Chatbot."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Central Configuration Constants (imported across src/ modules)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = BASE_DIR / "data" / "college_faq.csv"
FAISS_INDEX_PATH: Path = BASE_DIR / "data" / "college_faq.faiss"
METADATA_PATH: Path = BASE_DIR / "data" / "college_faq_meta.json"
TEST_REPORT_PATH: Path = BASE_DIR / "test_report.md"

EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME: str = "llama-3.3-70b-versatile"

TOP_K: int = 4
SIMILARITY_THRESHOLD: float = 0.40  # Tuned empirically via run_evaluation()

CHUNK_MAX_CHARS: int = 1200
CHUNK_OVERLAP_CHARS: int = 150

LLM_TEMPERATURE: float = 0.0
LLM_MAX_TOKENS: int = 512
LLM_TIMEOUT_SECONDS: float = 30.0
LLM_MAX_RETRIES: int = 3

FALLBACK_RESPONSE: str = "I could not find this information in the provided dataset."
