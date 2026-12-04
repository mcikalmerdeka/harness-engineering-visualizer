"""Shared presentation helpers for the harness visualizer."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import streamlit as st

from .trace import (
    ContextSnapshot,
    HarnessConfig,
    RetrievedChunk,
    RunTrace,
    StopReason,
    TraceStep,
    estimate_tokens,
    json_safe,
)

_STOP_LABELS = {
    "final_answer": "Final answer",
    "max_steps": "Max steps reached",
    "timeout": "Timed out",
    "tool_error": "Tool error",
    "model_error": "Model error",
}
_STOP_ICONS = {
    "final_answer": ":material/check_circle:",
    "max_steps": ":material/stairs:",
    "timeout": ":material/timer:",
    "tool_error": ":material/build:",
    "model_error": ":material/error:",
}
_STOP_COLORS = {
    "final_answer": "green",
    "max_steps": "orange",
    "timeout": "orange",
    "tool_error": "red",
    "model_error": "red",
}
_STEP_ICONS = {
    "model": ":material/memory:",
    "tool": ":material/build:",
    "error": ":material/error:",
    "stop": ":material/flag:",
}
_STEP_COLORS = {
    "model": "blue",
    "tool": "violet",
    "error": "red",
    "stop": "gray",
}


def format_tokens(value: int) -> str:
    """Format a token count with thousands separators."""
    return f"{int(value):,}"


def format_ms(value: float | None) -> str:
    """Format milliseconds as ms or seconds."""
    if value is None:
        return "—"
    if value < 1000:
        return f"{value:.0f} ms"
    return f"{value / 1000:.1f} s"


def format_duration(seconds: float) -> str:
    """Format a duration for the run summary."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes = int(seconds // 60)
    remainder = int(seconds % 60)
    return f"{minutes}m {remainder}s"


def stop_reason_label(reason: StopReason) -> str:
    """Human label for a stop reason."""
    return _STOP_LABELS.get(reason, str(reason))


def stop_reason_icon(reason: StopReason) -> str:
    """Material icon for a stop reason."""
    return _STOP_ICONS.get(reason, ":material/flag:")


def _stop_reason_color(reason: StopReason) -> str:
    return _STOP_COLORS.get(reason, "gray")


def _time_label(value) -> str:
    try:
        return value.astimezone().strftime("%H:%M:%S")
    except Exception:  # noqa: BLE001 - naive datetimes are still displayable
        return value.strftime("%H:%M:%S")


def trace_label(trace: RunTrace) -> str:
    """Compact label for the run selector."""
    query = trace.query if len(trace.query) <= 42 else f"{trace.query[:39]}…"
    return f"{_time_label(trace.started_at)} · {query} · {stop_reason_label(trace.stop_reason)}"


def render_header_badges(
    effort: str,
    index_ready: bool,
    last_trace: RunTrace | None,
    run_count: int,
    chat_turns: int,
) -> None:
    """Render the status strip below the page title."""
    with st.container(horizontal=True):
        st.badge(
            f"GPT-6 Luna · {effort}",
            icon=":material/model_training:",
            color="blue",
        )
        st.badge(
            "Index ready" if index_ready else "No index",
            icon=":material/database:",
            color="green" if index_ready else "gray",
        )
        if last_trace is not None:
            st.badge(
                stop_reason_label(last_trace.stop_reason),
                icon=stop_reason_icon(last_trace.stop_reason),
                color=_stop_reason_color(last_trace.stop_reason),
            )
        if run_count:
            st.badge(
                f"{run_count} run{'s' if run_count != 1 else ''}",
                icon=":material/history:",
                color="violet",
            )
        if chat_turns:
            st.badge(
                f"{chat_turns} chat turn{'s' if chat_turns != 1 else ''}",
                icon=":material/chat:",
                color="orange",
            )


def render_stop_badge(reason: StopReason) -> None:
    """Render one stop-reason badge."""
    st.badge(
        stop_reason_label(reason),
        icon=stop_reason_icon(reason),
        color=_stop_reason_color(reason),
    )


def render_token_budget(snapshot: ContextSnapshot) -> None:
    """Render a native stacked budget bar and the layer table."""
    chart_data = {
        layer.name: [layer.tokens]
        for layer in snapshot.layers
        if layer.tokens > 0
    }
    if chart_data:
        st.bar_chart(chart_data, horizontal=True, stack=True, height=120)

    total = snapshot.total_tokens
    rows = [
        {
            "Layer": layer.name,
            "Tokens": layer.tokens,
            "Share": f"{(layer.tokens / total):.1%}" if total else "0.0%",
            "Source": layer.source,
            "Included": layer.included,
        }
        for layer in snapshot.layers
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Tokens": st.column_config.NumberColumn("Tokens", format="%d"),
            "Included": st.column_config.CheckboxColumn("Included"),
        },
    )
    st.caption(
        f"Estimated total: {format_tokens(total)} tokens · "
        "provider-reported usage appears in the trace"
    )


def render_layer_details(snapshot: ContextSnapshot) -> None:
    """Render every layer's content behind an expander."""
    for layer in snapshot.layers:
        with st.expander(f"{layer.name} · {format_tokens(layer.tokens)} tokens"):
            if layer.note:
                st.caption(layer.note)
            if not layer.included:
                st.caption("Not included in this run.")
                continue
            st.code(layer.content or "—", language="text")


def render_messages(snapshot: ContextSnapshot) -> None:
    """Render the exact initial message list."""
    for message in snapshot.messages:
        role = str(message.get("role", "user"))
        content = str(message.get("content", ""))
        tokens = estimate_tokens(content)
        with st.expander(f"{role.title()} message · ~{format_tokens(tokens)} tokens"):
            st.code(content or "—", language="text")


def render_retrieval_chunks(chunks: Sequence[RetrievedChunk]) -> None:
    """Render the retrieval table and full chunk previews."""
    if not chunks:
        st.caption("No chunks were retrieved.")
        return

    rows = [
        {
            "Rank": chunk.rank,
            "Page": chunk.page_label or "—",
            "Distance": chunk.distance,
            "Preview": chunk.text[:100] + ("…" if len(chunk.text) > 100 else ""),
        }
        for chunk in chunks
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", format="%d"),
            "Distance": st.column_config.NumberColumn("Distance", format="%.4f"),
            "Preview": st.column_config.TextColumn("Preview", width="large"),
        },
    )
    for chunk in chunks:
        label = f"Chunk {chunk.rank} · {chunk.source} · page {chunk.page_label or '—'}"
        with st.expander(label):
            if chunk.distance is not None:
                st.caption(f"FAISS distance {chunk.distance:.4f} · lower is closer")
            st.text(chunk.text)


def render_tool_schemas(schemas: Sequence[Mapping[str, Any]]) -> None:
    """Render the exact tool schemas bound to the model."""
    if not schemas:
        st.caption("No tools are bound to the model.")
        return
    for schema in schemas:
        title = str(schema.get("title") or schema.get("name") or "Tool schema")
        with st.expander(title):
            st.json(schema)


def render_context_snapshot(snapshot: ContextSnapshot, compact: bool = False) -> None:
    """Render the token budget, messages, retrieval, schemas, and raw JSON."""
    render_token_budget(snapshot)

    if compact:
        with st.expander("Messages the model receives"):
            render_messages(snapshot)
        with st.expander("Retrieved chunks"):
            render_retrieval_chunks(snapshot.retrieval)
        with st.expander("Tool schemas"):
            render_tool_schemas(snapshot.tool_schemas)
    else:
        st.subheader("Messages the model receives")
        render_messages(snapshot)
        st.subheader("Retrieved chunks")
        render_retrieval_chunks(snapshot.retrieval)
        st.subheader("Tool schemas")
        render_tool_schemas(snapshot.tool_schemas)

    with st.expander("Layer contents"):
        render_layer_details(snapshot)

    raw = json.dumps(snapshot.to_dict(), indent=2, default=str)
    with st.expander("Raw context JSON"):
        st.code(raw, language="json")
        st.download_button(
            "Download context JSON",
            data=raw,
            file_name="context.json",
            mime="application/json",
            key=f"context-json-{compact}-{snapshot.total_tokens}-{len(snapshot.messages)}",
        )


def render_run_summary(trace: RunTrace) -> None:
    """Render the run metrics and stop reason."""
    model_calls = sum(step.kind == "model" for step in trace.steps)
    tool_calls = sum(step.kind == "tool" for step in trace.steps)
    duration = (trace.ended_at - trace.started_at).total_seconds()

    columns = st.columns(4)
    columns[0].metric("Model calls", model_calls)
    columns[1].metric("Tool calls", tool_calls)
    columns[2].metric(
        "Tokens",
        format_tokens(trace.usage.total_tokens),
        help="Estimated" if trace.usage.estimated else "Provider-reported",
    )
    columns[3].metric("Duration", format_duration(duration))

    with st.container(horizontal=True):
        render_stop_badge(trace.stop_reason)
        if trace.usage.reasoning_tokens:
            st.badge(
                f"{format_tokens(trace.usage.reasoning_tokens)} reasoning tokens",
                icon=":material/psychology:",
                color="violet",
            )
        if trace.usage.estimated:
            st.badge(
                "Estimated usage",
                icon=":material/calculate:",
                color="orange",
            )
    if trace.error:
        st.caption(f"Error: {trace.error}")


def _truncate(text: str, limit: int = 900) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n\n… (truncated)"


def render_step_card(step: TraceStep, expanded: bool = False) -> None:
    """Render one timeline step with its arguments, result, and metadata."""
    with st.container(border=True):
        with st.container(horizontal=True):
            st.badge(
                f"Step {step.index}",
                icon=_STEP_ICONS.get(step.kind, ":material/circle:"),
                color=_STEP_COLORS.get(step.kind, "gray"),
            )
            st.markdown(f"**{step.title}**")
            if step.latency_ms is not None:
                st.caption(format_ms(step.latency_ms))
            if step.usage is not None:
                st.caption(f"{format_tokens(step.usage.total_tokens)} tokens")

        if step.detail:
            if step.kind in {"model", "tool"}:
                st.code(_truncate(step.detail), language="text")
            else:
                st.caption(_truncate(step.detail))

        if step.tool_call is not None:
            call = step.tool_call
            st.caption(f"Arguments · {format_ms(call.latency_ms)}")
            st.json(json_safe(call.arguments))
            if call.result is not None:
                st.code(_truncate(call.result), language="text")

        if step.error:
            st.error(step.error)

        if step.raw:
            with st.expander("Raw message", expanded=expanded):
                st.json(step.raw)


def render_timeline(
    steps: Sequence[TraceStep],
    kind_filter: str = "All",
) -> None:
    """Render a filtered sequence of step cards."""
    filtered = list(steps)
    if kind_filter != "All":
        filtered = [step for step in filtered if step.kind == kind_filter.lower()]
    if not filtered:
        st.caption("No steps match this filter.")
        return
    for step in filtered:
        render_step_card(step)


def _display(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value) or "—"
    if isinstance(value, float):
        return f"{value:g}"
    text = str(value)
    return text if len(text) <= 80 else f"{text[:77]}…"


def config_diff_rows(
    trace_config: HarnessConfig,
    current_config: HarnessConfig,
) -> list[dict[str, Any]]:
    """Compare raw config values, truncating only for display."""
    trace_values = trace_config.to_dict()
    current_values = current_config.to_dict()
    rows = []
    for field, trace_raw in trace_values.items():
        current_raw = current_values[field]
        rows.append(
            {
                "Setting": field.replace("_", " ").title(),
                "Trace": _display(trace_raw),
                "Current": _display(current_raw),
                "Changed": trace_raw != current_raw,
            }
        )
    return rows


def render_config_diff(
    trace_config: HarnessConfig,
    current_config: HarnessConfig,
) -> None:
    """Show which current settings differ from the recorded run."""
    trace_values = trace_config.to_dict()
    current_values = current_config.to_dict()
    st.dataframe(
        config_diff_rows(trace_config, current_config),
        hide_index=True,
        column_config={"Changed": st.column_config.CheckboxColumn("Changed")},
    )

    changed_long = [
        (field, trace_values[field], current_values[field])
        for field in trace_values
        if trace_values[field] != current_values[field]
        and isinstance(trace_values[field], str)
        and (
            len(trace_values[field]) > 80
            or len(str(current_values[field])) > 80
        )
    ]
    if changed_long:
        with st.expander("Changed long values"):
            for field, trace_raw, current_raw in changed_long:
                st.markdown(f"**{field.replace('_', ' ').title()}**")
                st.code(f"Trace:\n{trace_raw}", language="text")
                st.code(f"Current:\n{current_raw}", language="text")

    st.caption("Recorded traces keep their original configuration.")


def render_missing_key_card() -> None:
    """Show the two supported ways to configure the provider key."""
    st.error(
        "OPENAI_API_KEY is not configured, so GPT-6 Luna and the embedding "
        "model cannot run."
    )
    st.code(
        "OPENAI_API_KEY=sk-...\n"
        '# Streamlit Secrets: OPENAI_API_KEY = "sk-..."',
        language="bash",
    )
    st.caption("Add the key to `.env` locally or Streamlit Secrets on Community Cloud.")


def render_empty_state(
    title: str,
    body: str,
    action_label: str | None = None,
    on_click: Callable[[], None] | None = None,
) -> None:
    """Render a bordered empty state with an optional navigation action."""
    with st.container(border=True):
        st.subheader(title)
        st.caption(body)
        if action_label and on_click is not None:
            st.button(action_label, on_click=on_click)
