"""Groq LLM client with strict grounding system prompt, timeouts, and retries."""

from __future__ import annotations

import logging
import os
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
    RateLimitError,
)

from src.chatbot import (
    FALLBACK_RESPONSE,
    LLM_MAX_RETRIES,
    LLM_MAX_TOKENS,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
)
from src.retriever import RetrievedSource

logger = logging.getLogger(__name__)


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

    context_block = format_context(sources)
    user_prompt = (
        f"CONTEXT:\n{context_block}\n\n"
        f"USER QUESTION:\n{query.strip()}\n\n"
        "Remember: Answer ONLY from CONTEXT. If the exact entity, condition, or answer is absent, "
        f'reply with ONLY: "{FALLBACK_RESPONSE}"'
    )

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = (response.choices[0].message.content or "").strip()
            return content if content else FALLBACK_RESPONSE

        except AuthenticationError as exc:
            logger.error("Groq authentication failed: %s", exc)
            raise LLMClientError(
                "Groq API authentication failed. Please verify that GROQ_API_KEY in .env is valid."
            ) from exc

        except BadRequestError as exc:
            logger.error("Groq bad request for model '%s': %s", model_name, exc)
            raise LLMClientError(
                f"Groq rejected the request for model '{model_name}'. Check model name and parameters."
            ) from exc

        except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
            last_error = exc
            wait_seconds = 1.0 * (2**attempt)
            logger.warning(
                "Transient Groq error (%s) on attempt %d/%d; retrying in %.1fs...",
                type(exc).__name__,
                attempt + 1,
                max_retries,
                wait_seconds,
            )
            if attempt < max_retries - 1:
                time.sleep(wait_seconds)

        except APIStatusError as exc:
            last_error = exc
            if exc.status_code >= 500 and attempt < max_retries - 1:
                wait_seconds = 1.0 * (2**attempt)
                logger.warning(
                    "Groq server error HTTP %s on attempt %d/%d; retrying in %.1fs...",
                    exc.status_code,
                    attempt + 1,
                    max_retries,
                    wait_seconds,
                )
                time.sleep(wait_seconds)
            else:
                logger.error("Groq API error (HTTP %s): %s", exc.status_code, exc)
                raise LLMClientError(
                    f"Groq API returned HTTP {exc.status_code}. Please try again shortly."
                ) from exc

        except Exception as exc:
            logger.exception("Unexpected error during Groq completion.")
            raise LLMClientError(f"Unexpected LLM error: {exc}") from exc

    logger.error("Groq API failed after %d attempts: %s", max_retries, last_error)
    raise LLMClientError(
        "Unable to reach Groq API after multiple retries. Check your network connection or rate limits."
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
        print("\nExpected configuration check:", err)
