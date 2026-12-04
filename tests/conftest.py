from datetime import datetime, timedelta

from langchain_core.messages import AIMessage

from harnessviz.trace import (
    ContextLayer,
    ContextSnapshot,
    HarnessConfig,
    RetrievedChunk,
    RunTrace,
    TokenUsage,
    TraceStep,
)


def make_config(**overrides):
    values = {
        "effort": "Low",
        "system_prompt": "You are an AtlasPay assistant.",
        "max_steps": 4,
        "timeout_seconds": 120.0,
        "memory_max_messages": 4,
        "rag_enabled": False,
        "rag_top_k": 3,
        "enabled_tools": ("calculate_metric", "get_current_time"),
        "tool_error_policy": "stop",
    }
    values.update(overrides)
    return HarnessConfig(**values)


def make_chunk(rank=1, text="STAM measures transactions per merchant.", page_label="3"):
    return RetrievedChunk(
        rank=rank,
        text=text,
        page_label=page_label,
        source="Product Strategy & Decision Handbook - Atlas Pay.pdf",
        distance=0.12,
    )


def make_snapshot(config=None, query="What is STAM?", chunks=None):
    config = config or make_config()
    chunks = list(chunks or [])
    return ContextSnapshot(
        query=query,
        config=config,
        messages=(
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": query},
        ),
        layers=(
            ContextLayer("System instructions", config.system_prompt, 10, "config"),
            ContextLayer("User query", query, 4, "input"),
        ),
        tool_schemas=(),
        retrieval=tuple(chunks),
        total_tokens=14,
        estimated=True,
    )


def make_trace(**overrides):
    config = overrides.pop("config", make_config())
    snapshot = overrides.pop("snapshot", make_snapshot(config=config))
    started = overrides.pop("started_at", datetime(2026, 12, 4, 12, 0, 0))
    values = {
        "id": "run-20261204-120000-abcd1234",
        "query": snapshot.query,
        "config": config,
        "context": snapshot,
        "steps": (
            TraceStep(1, "model", "Final answer", detail="STAM is 250."),
            TraceStep(2, "stop", "Final answer", detail="The model returned a final answer."),
        ),
        "messages": (),
        "final_answer": "STAM is 250.",
        "stop_reason": "final_answer",
        "usage": TokenUsage(100, 20, 120),
        "started_at": started,
        "ended_at": started + timedelta(seconds=2),
        "error": None,
    }
    values.update(overrides)
    return RunTrace(**values)


def make_ai_message(text="", tool_calls=None, usage=None, invalid_tool_calls=None):
    kwargs = {"content": text}
    if tool_calls is not None:
        kwargs["tool_calls"] = tool_calls
    if invalid_tool_calls is not None:
        kwargs["invalid_tool_calls"] = invalid_tool_calls
    if usage is not None:
        kwargs["usage_metadata"] = usage
    return AIMessage(**kwargs)


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response
