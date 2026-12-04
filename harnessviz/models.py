"""GPT-6 Luna and embedding model builders."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import EMBEDDING_MODEL, get_api_key

MODEL_LABEL = "GPT-6 Luna"
MODEL_ID = "gpt-6-luna"
EFFORT_LEVELS = ("None", "Low", "Medium", "High")
DEFAULT_EFFORT = "Low"
LLM_MAX_TOKENS = 8192


class MissingAPIKeyError(Exception):
    """Raised when the selected provider's API key is not configured."""


def _normalize_effort(effort: str) -> str:
    """Return the canonical effort label, case-insensitively."""
    for level in EFFORT_LEVELS:
        if effort.strip().lower() == level.lower():
            return level
    raise ValueError(
        f"Unsupported effort '{effort}'. Choose one of: {', '.join(EFFORT_LEVELS)}."
    )


def build_language_model(
    effort: str,
    timeout_seconds: float,
    tools: Sequence[BaseTool] = (),
) -> Runnable:
    """Build GPT-6 Luna with the chosen reasoning effort.

    GPT-6 Luna rejects function tools with ``reasoning_effort`` on
    ``/v1/chat/completions`` (verified against the live API), so this app
    always uses the Responses API. No temperature is sent.
    """
    normalized_effort = _normalize_effort(effort)
    api_key = get_api_key()
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not configured. Add it to your .env file or "
            "Streamlit secrets."
        )

    model = ChatOpenAI(
        model=MODEL_ID,
        api_key=api_key,
        max_tokens=LLM_MAX_TOKENS,
        reasoning_effort=normalized_effort.lower(),
        use_responses_api=True,
        timeout=timeout_seconds,
    )
    return model.bind_tools(list(tools)) if tools else model


def build_embeddings() -> OpenAIEmbeddings:
    """Build the OpenAI embedding client used by the FAISS index."""
    api_key = get_api_key()
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not configured. Add it to your .env file or "
            "Streamlit secrets."
        )
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
