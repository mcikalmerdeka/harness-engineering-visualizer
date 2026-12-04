"""Streamlit session keys, defaults, and state mutations."""

from __future__ import annotations

import streamlit as st

from .models import DEFAULT_EFFORT
from .prompts import DEFAULT_SYSTEM_PROMPT
from .tools import TOOLS
from .trace import HarnessConfig, RunTrace

STAGES = (
    "1 · Configure",
    "2 · Context",
    "3 · Run",
    "4 · Trace",
)

STAGE = "stage"
EFFORT = "effort"
SYSTEM_PROMPT = "system_prompt"
MEMORY_MAX = "memory_max_messages"
RAG_ENABLED = "rag_enabled"
RAG_TOP_K = "rag_top_k"
MAX_STEPS = "max_steps"
TIMEOUT_SECONDS = "timeout_seconds"
TOOL_ERROR_POLICY = "tool_error_policy"
QUERY = "query"
SCENARIO = "scenario"
PREVIEW = "preview"
PREVIEW_SIGNATURE = "preview_signature"
TRACES = "traces"
SELECTED_TRACE_ID = "selected_trace_id"
MESSAGES = "messages"

DEFAULT_MEMORY_MAX = 4
DEFAULT_RAG_ENABLED = True
DEFAULT_RAG_TOP_K = 3
DEFAULT_MAX_STEPS = 4
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_TOOL_ERROR_POLICY = "Stop"


def tool_state_key(name: str) -> str:
    """Return the session-state key for one tool toggle."""
    return f"tool_{name}"


def init_session_state() -> None:
    """Create every key the app expects exactly once."""
    state = st.session_state
    state.setdefault(STAGE, STAGES[0])
    state.setdefault(EFFORT, DEFAULT_EFFORT)
    state.setdefault(SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT)
    state.setdefault(MEMORY_MAX, DEFAULT_MEMORY_MAX)
    state.setdefault(RAG_ENABLED, DEFAULT_RAG_ENABLED)
    state.setdefault(RAG_TOP_K, DEFAULT_RAG_TOP_K)
    state.setdefault(MAX_STEPS, DEFAULT_MAX_STEPS)
    state.setdefault(TIMEOUT_SECONDS, DEFAULT_TIMEOUT_SECONDS)
    state.setdefault(TOOL_ERROR_POLICY, DEFAULT_TOOL_ERROR_POLICY)
    state.setdefault(QUERY, "")
    state.setdefault(SCENARIO, None)
    state.setdefault(PREVIEW, None)
    state.setdefault(PREVIEW_SIGNATURE, "")
    state.setdefault(TRACES, [])
    state.setdefault(SELECTED_TRACE_ID, None)
    state.setdefault(MESSAGES, [])
    for name in TOOLS:
        state.setdefault(tool_state_key(name), True)


def config_from_state() -> HarnessConfig:
    """Build the frozen config that applies to the next run."""
    state = st.session_state
    enabled_tools = tuple(
        name for name in TOOLS if bool(state.get(tool_state_key(name), True))
    )
    policy_label = str(state.get(TOOL_ERROR_POLICY, DEFAULT_TOOL_ERROR_POLICY))
    policy = "continue" if policy_label.strip().lower().startswith("continue") else "stop"
    return HarnessConfig(
        effort=str(state.get(EFFORT, DEFAULT_EFFORT)),
        system_prompt=str(state.get(SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT)),
        max_steps=int(state.get(MAX_STEPS, DEFAULT_MAX_STEPS)),
        timeout_seconds=float(state.get(TIMEOUT_SECONDS, DEFAULT_TIMEOUT_SECONDS)),
        memory_max_messages=int(state.get(MEMORY_MAX, DEFAULT_MEMORY_MAX)),
        rag_enabled=bool(state.get(RAG_ENABLED, DEFAULT_RAG_ENABLED)),
        rag_top_k=int(state.get(RAG_TOP_K, DEFAULT_RAG_TOP_K)),
        enabled_tools=enabled_tools,
        tool_error_policy=policy,
    )


def set_stage(stage: str) -> None:
    """Switch the active stage."""
    st.session_state[STAGE] = stage


def clear_preview() -> None:
    """Invalidate the current context preview."""
    st.session_state[PREVIEW] = None
    st.session_state[PREVIEW_SIGNATURE] = ""


def record_trace(trace: RunTrace) -> None:
    """Append and select an immutable run trace."""
    traces = list(st.session_state.get(TRACES, []))
    traces.append(trace)
    st.session_state[TRACES] = traces
    st.session_state[SELECTED_TRACE_ID] = trace.id


def latest_trace() -> RunTrace | None:
    """Return the most recently recorded trace."""
    traces = st.session_state.get(TRACES, [])
    return traces[-1] if traces else None


def trace_by_id(trace_id: str | None) -> RunTrace | None:
    """Find a trace by its ID."""
    if not trace_id:
        return None
    for trace in st.session_state.get(TRACES, []):
        if trace.id == trace_id:
            return trace
    return None


def selected_trace() -> RunTrace | None:
    """Return the trace selected in the Trace stage."""
    return trace_by_id(st.session_state.get(SELECTED_TRACE_ID))


def select_trace(trace_id: str) -> None:
    """Select a trace for the Trace stage."""
    st.session_state[SELECTED_TRACE_ID] = trace_id


def chat_messages() -> list[dict]:
    """Return the raw chat transcript."""
    return list(st.session_state.get(MESSAGES, []))


def history_for_context() -> list[dict[str, str]]:
    """Return only the role/content pairs used to build history."""
    return [
        {"role": str(message.get("role", "")), "content": str(message.get("content", ""))}
        for message in chat_messages()
        if message.get("role") in {"user", "assistant"}
    ]


def current_query(fallback: str = "") -> str:
    """Return the non-empty query widget value, falling back to a snapshot query."""
    value = st.session_state.get(QUERY)
    if value is None or not str(value).strip():
        return str(fallback).strip()
    return str(value).strip()


def append_turn(query: str, answer: str, trace_id: str) -> None:
    """Append one completed user/assistant turn to the transcript."""
    messages = list(st.session_state.get(MESSAGES, []))
    messages.append({"role": "user", "content": query})
    messages.append({"role": "assistant", "content": answer, "trace_id": trace_id})
    st.session_state[MESSAGES] = messages


def clear_chat() -> None:
    """Clear the transcript and preview without deleting trace history."""
    st.session_state[MESSAGES] = []
    clear_preview()


def reset_session() -> None:
    """Clear all session state and cached runtime resources."""
    st.session_state.clear()
    from . import runtime

    runtime.clear_caches()
