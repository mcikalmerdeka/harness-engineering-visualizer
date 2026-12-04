"""Build the exact context snapshot that the harness will execute."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .memory import history_window
from .prompts import DOCUMENT_ONLY_INSTRUCTIONS
from .trace import (
    ContextLayer,
    ContextSnapshot,
    HarnessConfig,
    RetrievedChunk,
    estimate_tokens,
)


def format_context_text(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with source and page labels."""
    if not chunks:
        return "No relevant chunks were retrieved."

    blocks: list[str] = []
    for chunk in chunks:
        location = f" · page {chunk.page_label}" if chunk.page_label else ""
        blocks.append(
            f"[Chunk {chunk.rank}{location} · {chunk.source}]\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def _human_message(query: str, context_text: str, rag_enabled: bool) -> str:
    if not rag_enabled:
        return f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\nQuestion: {query}"
    return (
        f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\n"
        f"Document context:\n{context_text}\n\n"
        f"Question: {query}"
    )


def _history_text(messages: Sequence[Mapping[str, Any]]) -> str:
    if not messages:
        return "No prior conversation"
    return "\n".join(
        f"{str(message['role']).title()}: {message['content']}" for message in messages
    )


def build_snapshot(
    query: str,
    config: HarnessConfig,
    history: Sequence[Mapping[str, Any]],
    chunks: Sequence[RetrievedChunk],
    tool_schemas: Sequence[Mapping[str, Any]],
) -> ContextSnapshot:
    """Assemble messages, token layers, and the retrieval view for one run."""
    window = history_window(history, config.memory_max_messages)
    context_text = format_context_text(chunks) if config.rag_enabled else ""
    human_message = _human_message(query, context_text, config.rag_enabled)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": config.system_prompt},
        *window.messages,
        {"role": "user", "content": human_message},
    ]

    history_content = _history_text(window.messages)
    history_tokens = sum(
        estimate_tokens(str(message["content"])) for message in window.messages
    )
    history_note = None
    if window.dropped:
        history_note = (
            f"{window.dropped} older message(s) dropped from the "
            f"{config.memory_max_messages}-message window."
        )

    retrieved_included = config.rag_enabled and bool(chunks)
    if not config.rag_enabled:
        retrieved_note = "Retrieval disabled for this run."
    elif not chunks:
        retrieved_note = "No relevant chunks retrieved."
    else:
        retrieved_note = None

    schema_text = (
        json.dumps(list(tool_schemas), indent=2, default=str) if tool_schemas else ""
    )

    layers = (
        ContextLayer(
            name="System instructions",
            content=config.system_prompt,
            tokens=estimate_tokens(config.system_prompt),
            source="config",
        ),
        ContextLayer(
            name="Conversation history",
            content=history_content,
            tokens=history_tokens,
            source="chat",
            included=bool(window.messages),
            note=history_note,
        ),
        ContextLayer(
            name="Retrieved knowledge",
            content=context_text,
            tokens=estimate_tokens(context_text) if retrieved_included else 0,
            source="FAISS",
            included=retrieved_included,
            note=retrieved_note,
        ),
        ContextLayer(
            name="User query",
            content=query,
            tokens=estimate_tokens(query),
            source="input",
        ),
        ContextLayer(
            name="Tool schemas",
            content=schema_text,
            tokens=estimate_tokens(schema_text) if tool_schemas else 0,
            source="tools",
            included=bool(tool_schemas),
            note=None if tool_schemas else "No tools bound to the model.",
        ),
        ContextLayer(
            name="Message formatting",
            content=f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\nDocument context:\n\nQuestion: "
            if config.rag_enabled
            else f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\nQuestion: ",
            tokens=estimate_tokens(
                f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\nDocument context:\n\nQuestion: "
                if config.rag_enabled
                else f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\nQuestion: "
            ),
            source="template",
        ),
    )

    total_tokens = sum(layer.tokens for layer in layers)
    return ContextSnapshot(
        query=query,
        config=config,
        messages=tuple(messages),
        layers=layers,
        tool_schemas=tuple(dict(schema) for schema in tool_schemas),
        retrieval=tuple(chunks),
        total_tokens=total_tokens,
        estimated=True,
        history_included=window.included,
        history_dropped=window.dropped,
    )


def preview_signature(
    config: HarnessConfig,
    query: str,
    history: Sequence[Mapping[str, Any]],
    index_state: str,
) -> str:
    """Hash everything that should invalidate a context preview."""
    normalized_history = [
        {"role": str(message.get("role", "")), "content": str(message.get("content", ""))}
        for message in history
        if message.get("role") in {"user", "assistant"}
    ]
    payload = {
        "config": config.to_dict(),
        "query": query,
        "history": normalized_history,
        "index": index_state,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
