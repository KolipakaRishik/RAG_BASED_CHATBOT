"""Groq LLM client with strict grounding prompt, model availability fallback, and retries."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Sequence

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)

from src.chatbot import (
    FALLBACK_RESPONSE,
    LLM_FALLBACK_MODELS,
    LLM_MAX_RETRIES,
    LLM_MAX_TOKENS,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
)
from src.retriever import RetrievedSource

logger = logging.getLogger(__name__)

_AVAILABLE_MODELS_LOCK = threading.Lock()
_CACHED_AVAILABLE_MODELS: set[str] | None = None


class LLMClientError(RuntimeError):
    """User-friendly error raised when the Groq LLM call cannot be completed."""


SYSTEM_PROMPT = f"""You are a strictly grounded College FAQ assistant for Meridian Institute of Technology & Management (MITM).

MANDATORY GROUNDING RULES:
1. Answer ONLY using facts explicitly stated in the CONTEXT block below.
2. NEVER use general knowledge, assumptions, extrapolation, or outside facts.
3. NEAR-MISS & ENTITY-CONDITION CHECK: Pay strict attention to qualifiers, entities, and conditions in the user's question (for example: international students vs. domestic students, specific degree/branch names, off-campus vs. on-campus, specific dates or eligibility rules). If the context covers a different group or condition and does NOT explicitly cover what the user asked for, you MUST refuse. Do NOT substitute domestic rules/fees for international inquiries or vice versa.
4. If the answer is missing or only partially matches without covering the specific condition asked, output EXACTLY and ONLY this single sentence (no extra words, no citations, no punctuation changes):
{FALLBACK_RESPONSE}
5. When the answer IS explicitly supported by the context, give a concise, clear, structured response and cite the supporting source IDs inline using the exact format [Source #<id>] (e.g., [Source #17])."""


def format_context(sources: Sequence[RetrievedSource]) -> str:
    """Format retrieved FAQ sources into a structured context block for the prompt."""
    blocks: list[str] = []
    for item in sources:
        doc = item.doc
        blocks.append(
            f"[Source #{doc.row_id}] (Category: {doc.category}, Similarity: {item.cosine_score:.3f})\n"
            f"Question: {doc.question}\n"
            f"Answer: {doc.answer}"
        )
    return "\n\n---\n\n".join(blocks)


def _get_api_key() -> str:
    """Load GROQ_API_KEY from environment/.env and validate it is configured."""
    load_dotenv(override=False)
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise LLMClientError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env and set your Groq API key, "
            "or export GROQ_API_KEY in your environment."
        )
    return api_key


def _extract_groq_error_body(exc: APIStatusError) -> str:
    """Extract the raw Groq error response body for clear diagnostic logging."""
    body = getattr(exc, "body", None)
    if body is not None:
        try:
            return json.dumps(body, ensure_ascii=False)
        except TypeError:
            return str(body)
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            return response.text
        except Exception:
            pass
    return str(exc)


def _get_available_models(client: Groq) -> set[str] | None:
    """Fetch and cache currently available Groq model IDs from /openai/v1/models."""
    global _CACHED_AVAILABLE_MODELS
    with _AVAILABLE_MODELS_LOCK:
        if _CACHED_AVAILABLE_MODELS is not None:
            return _CACHED_AVAILABLE_MODELS
        try:
            models_resp = client.models.list()
            available = {m.id for m in getattr(models_resp, "data", []) if getattr(m, "id", None)}
            if available:
                _CACHED_AVAILABLE_MODELS = available
                logger.info("Discovered %d available Groq model(s).", len(available))
            return _CACHED_AVAILABLE_MODELS
        except AuthenticationError:
            raise
        except APIStatusError as exc:
            logger.warning(
                "Could not list Groq models (HTTP %s): %s",
                exc.status_code,
                _extract_groq_error_body(exc),
            )
            return None
        except Exception as exc:
            logger.warning("Could not list Groq models (%s); using static fallback order.", exc)
            return None


def _build_candidate_models(primary_model: str, client: Groq) -> list[str]:
    """Build an ordered, deduplicated list of candidate chat models to try."""
    ordered: list[str] = []
    for candidate in (primary_model, *LLM_FALLBACK_MODELS):
        if candidate and candidate not in ordered:
            ordered.append(candidate)

    available = _get_available_models(client)
    if not available:
        return ordered

    filtered = [m for m in ordered if m in available]
    if filtered:
        if primary_model not in available:
            logger.warning(
                "Configured model '%s' is not in Groq's active models list; falling back to %s.",
                primary_model,
                filtered,
            )
        return filtered

    logger.warning(
        "None of %s matched Groq's active models list; attempting configured list directly.",
        ordered,
    )
    return ordered


def generate_grounded_answer(
    query: str,
    sources: Sequence[RetrievedSource],
    model_name: str = LLM_MODEL_NAME,
    temperature: float = LLM_TEMPERATURE,
    max_tokens: int = LLM_MAX_TOKENS,
    timeout: float = LLM_TIMEOUT_SECONDS,
    max_retries: int = LLM_MAX_RETRIES,
) -> str:
    """Generate a strictly grounded answer from retrieved context via Groq API."""
    if not sources:
        return FALLBACK_RESPONSE

    api_key = _get_api_key()
    client = Groq(api_key=api_key, timeout=timeout)

    try:
        candidate_models = _build_candidate_models(model_name, client)
    except AuthenticationError as exc:
        body = _extract_groq_error_body(exc)
        logger.error("Groq authentication failed (HTTP %s): %s", exc.status_code, body)
        raise LLMClientError(
            "Groq API authentication failed. Please verify that GROQ_API_KEY in .env is valid."
        ) from exc

    context_block = format_context(sources)
    user_prompt = (
        f"CONTEXT:\n{context_block}\n\n"
        f"USER QUESTION:\n{query.strip()}\n\n"
        "Remember: Answer ONLY from CONTEXT. If the exact entity, condition, or answer is absent, "
        f'reply with ONLY: "{FALLBACK_RESPONSE}"'
    )

    last_error: Exception | None = None
    last_error_detail: str = ""

    for active_model in candidate_models:
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model=active_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = (response.choices[0].message.content or "").strip()
                if content:
                    content = re.sub(r"(\d)[\u202f\u00a0]+%", r"\1%", content)
                    content = content.replace("\u202f", " ").replace("\u00a0", " ")
                    content = re.sub(r"【(Source #[A-Za-z0-9_-]+)】", r"[\1]", content)
                if active_model != model_name:
                    logger.info("Succeeded using fallback Groq model '%s'.", active_model)
                return content if content else FALLBACK_RESPONSE

            except AuthenticationError as exc:
                body = _extract_groq_error_body(exc)
                logger.error("Groq authentication failed (HTTP %s): %s", exc.status_code, body)
                raise LLMClientError(
                    "Groq API authentication failed. Please verify that GROQ_API_KEY in .env is valid."
                ) from exc

            except (NotFoundError, BadRequestError) as exc:
                body = _extract_groq_error_body(exc)
                last_error = exc
                last_error_detail = f"HTTP {exc.status_code}: {body}"
                logger.warning(
                    "Groq model '%s' failed (%s); falling back to next model if available.",
                    active_model,
                    last_error_detail,
                )
                break  # Move immediately to next fallback model

            except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
                last_error = exc
                if isinstance(exc, APIStatusError):
                    last_error_detail = f"HTTP {exc.status_code}: {_extract_groq_error_body(exc)}"
                else:
                    last_error_detail = f"{type(exc).__name__}: {exc}"
                wait_seconds = 1.0 * (2**attempt)
                logger.warning(
                    "Transient Groq error on model '%s' (%s) attempt %d/%d; retrying in %.1fs...",
                    active_model,
                    last_error_detail,
                    attempt + 1,
                    max_retries,
                    wait_seconds,
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_seconds)

            except APIStatusError as exc:
                body = _extract_groq_error_body(exc)
                last_error = exc
                last_error_detail = f"HTTP {exc.status_code}: {body}"
                if exc.status_code >= 500 and attempt < max_retries - 1:
                    wait_seconds = 1.0 * (2**attempt)
                    logger.warning(
                        "Groq server error on model '%s' (%s) attempt %d/%d; retrying in %.1fs...",
                        active_model,
                        last_error_detail,
                        attempt + 1,
                        max_retries,
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
                else:
                    logger.error(
                        "Groq API error on model '%s' (%s); trying next fallback model if available.",
                        active_model,
                        last_error_detail,
                    )
                    break

            except Exception as exc:
                logger.exception("Unexpected error during Groq completion on '%s'.", active_model)
                raise LLMClientError(f"Unexpected LLM error: {exc}") from exc

    logger.error(
        "All Groq model candidates %s failed. Last error: %s",
        candidate_models,
        last_error_detail or last_error,
    )
    raise LLMClientError(
        f"Groq request failed across fallback models ({last_error_detail or last_error})."
    ) from last_error


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    from src.retriever import retrieve
    from src.vector_store import load_or_build_vector_store

    store = load_or_build_vector_store()
    sample = retrieve("What is the NAAC accreditation grade?", store)
    print("Formatted context preview:\n", format_context(sample.sources[:2]))
    try:
        ans = generate_grounded_answer(sample.query, sample.sources)
        print("\nLLM Answer:", ans)
    except LLMClientError as err:
        print("\nGroq error:", err)
