"""Conversation history windowing with visible truncation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HistoryWindow:
    """The messages included in the next prompt and what was dropped."""

    messages: tuple[dict[str, str], ...]
    included: int
    dropped: int


def history_window(
    messages: Sequence[Mapping[str, Any]],
    max_messages: int,
) -> HistoryWindow:
    """Keep the most recent conversational messages, starting with a user turn."""
    eligible: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role", ""))
        content = str(message.get("content", "") or "")
        if role in {"user", "assistant"} and content.strip():
            eligible.append({"role": role, "content": content})

    if max_messages <= 0:
        return HistoryWindow(messages=(), included=0, dropped=len(eligible))

    window = eligible[-max_messages:]
    while window and window[0]["role"] != "user":
        window.pop(0)

    return HistoryWindow(
        messages=tuple(window),
        included=len(window),
        dropped=len(eligible) - len(window),
    )
