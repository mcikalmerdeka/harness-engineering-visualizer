"""Immutable harness trace contract and serialization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Literal, Sequence
from uuid import uuid4

StopReason = Literal[
    "final_answer",
    "max_steps",
    "timeout",
    "tool_error",
    "model_error",
]
StepKind = Literal["model", "tool", "error", "stop"]


@lru_cache(maxsize=1)
def _token_encoder():
    """Load the tokenizer lazily; return None when tiktoken is unavailable."""
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except Exception:  # noqa: BLE001 - estimation must never break a run
        return None


def estimate_tokens(text: str) -> int:
    """Estimate token count, labeling the result as approximate in the UI."""
    if not text:
        return 0
    encoder = _token_encoder()
    if encoder is not None:
        try:
            return len(encoder.encode(text))
        except Exception:  # noqa: BLE001 - fall back to the character heuristic
            pass
    return max(1, len(text) // 4)


def message_text(message: Any) -> str:
    """Extract clean text from a LangChain message or a trace dict.

    Responses API messages can carry a list of text and function-call blocks;
    only text blocks are included here.
    """
    if isinstance(message, dict):
        if "content" in message:
            return message_text(message["content"])
        if "text" in message:
            return str(message["text"])
        return ""

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return message_text(content)
    if not isinstance(content, list):
        return "" if content is None else str(content)

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if isinstance(block, dict):
            block_type = block.get("type")
            if block_type in {"function_call", "reasoning"}:
                continue
            if block_type in {"text", "output_text"} or (
                block_type is None and "text" in block
            ):
                text = block.get("text")
                if text:
                    parts.append(str(text))
            continue
        block_type = getattr(block, "type", None)
        if block_type in {"function_call", "reasoning"}:
            continue
        if block_type in {"text", "output_text", None}:
            text = getattr(block, "text", None)
            if text:
                parts.append(str(text))
    return "\n".join(part for part in parts if part)


def usage_from_response(
    response: Any,
    messages: Sequence[Any],
    text: str,
) -> TokenUsage:
    """Read provider usage, falling back to an explicitly estimated count."""
    usage = getattr(response, "usage_metadata", None)
    if usage:
        prompt = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        completion = usage.get("output_tokens", usage.get("completion_tokens", 0))
        total = usage.get("total_tokens", int(prompt) + int(completion))
        details = usage.get("output_token_details") or {}
        reasoning = details.get("reasoning", 0)
        return TokenUsage(
            prompt_tokens=int(prompt),
            completion_tokens=int(completion),
            total_tokens=int(total),
            reasoning_tokens=int(reasoning or 0),
            estimated=False,
        )

    response_metadata = getattr(response, "response_metadata", None) or {}
    token_usage = response_metadata.get("token_usage") or {}
    if token_usage:
        prompt = token_usage.get("prompt_tokens", 0)
        completion = token_usage.get("completion_tokens", 0)
        total = token_usage.get("total_tokens", int(prompt) + int(completion))
        return TokenUsage(
            prompt_tokens=int(prompt),
            completion_tokens=int(completion),
            total_tokens=int(total),
            estimated=False,
        )

    prompt_estimate = sum(estimate_tokens(message_text(message)) for message in messages)
    completion_estimate = estimate_tokens(text)
    return TokenUsage(
        prompt_tokens=prompt_estimate,
        completion_tokens=completion_estimate,
        total_tokens=prompt_estimate + completion_estimate,
        estimated=True,
    )


def add_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    """Accumulate usage across model calls."""
    return TokenUsage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
        reasoning_tokens=first.reasoning_tokens + second.reasoning_tokens,
        estimated=first.estimated or second.estimated,
    )


def new_run_id(now: datetime | None = None) -> str:
    """Create a readable, unique run identifier."""
    timestamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    return f"run-{timestamp}-{uuid4().hex[:8]}"


def message_to_trace_dict(message: Any) -> dict[str, Any]:
    """Serialize a LangChain message without losing role or content."""
    try:
        from langchain_core.messages import message_to_dict

        return json_safe(message_to_dict(message))
    except Exception:  # noqa: BLE001 - a trace must survive serialization gaps
        return {
            "type": getattr(message, "type", type(message).__name__),
            "content": message_text(message),
        }


def json_safe(value: Any) -> Any:
    """Convert trace values into JSON-serializable structures."""
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted((json_safe(item) for item in value), key=str)
    return value


def is_dataclass(value: Any) -> bool:
    """Small wrapper that keeps json_safe readable."""
    from dataclasses import is_dataclass as _is_dataclass

    return _is_dataclass(value) and not isinstance(value, type)


@dataclass(frozen=True)
class HarnessConfig:
    """The configuration that shaped one run."""

    effort: str
    system_prompt: str
    max_steps: int
    timeout_seconds: float
    memory_max_messages: int
    rag_enabled: bool
    rag_top_k: int
    enabled_tools: tuple[str, ...]
    tool_error_policy: Literal["stop", "continue"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "effort": self.effort,
            "system_prompt": self.system_prompt,
            "max_steps": self.max_steps,
            "timeout_seconds": self.timeout_seconds,
            "memory_max_messages": self.memory_max_messages,
            "rag_enabled": self.rag_enabled,
            "rag_top_k": self.rag_top_k,
            "enabled_tools": list(self.enabled_tools),
            "tool_error_policy": self.tool_error_policy,
        }


@dataclass(frozen=True)
class TokenUsage:
    """Provider-reported or explicitly estimated token usage."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int = 0
    estimated: bool = False


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation attached to a trace step."""

    id: str
    name: str
    arguments: dict[str, Any]
    result: str | None = None
    error: str | None = None
    latency_ms: int | None = None


@dataclass(frozen=True)
class TraceStep:
    """One visible event in the harness timeline."""

    index: int
    kind: StepKind
    title: str
    detail: str | None = None
    tool_call: ToolCall | None = None
    usage: TokenUsage | None = None
    latency_ms: int | None = None
    error: str | None = None
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class ContextLayer:
    """One token-budget layer shown in the Context stage."""

    name: str
    content: str
    tokens: int
    source: str
    included: bool = True
    note: str | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """One structured FAISS retrieval result."""

    rank: int
    text: str
    page_label: str | None
    source: str
    distance: float | None


@dataclass(frozen=True)
class ContextSnapshot:
    """The exact initial input assembled for a harness run."""

    query: str
    config: HarnessConfig
    messages: tuple[dict[str, Any], ...]
    layers: tuple[ContextLayer, ...]
    tool_schemas: tuple[dict[str, Any], ...]
    retrieval: tuple[RetrievedChunk, ...]
    total_tokens: int
    estimated: bool = True
    history_included: int = 0
    history_dropped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


@dataclass(frozen=True)
class RunTrace:
    """One immutable record of a completed or failed harness run."""

    id: str
    query: str
    config: HarnessConfig
    context: ContextSnapshot
    steps: tuple[TraceStep, ...]
    messages: tuple[dict[str, Any], ...]
    final_answer: str | None
    stop_reason: StopReason
    usage: TokenUsage
    started_at: datetime
    ended_at: datetime
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))
