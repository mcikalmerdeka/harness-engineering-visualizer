"""Stage 4: inspect immutable run traces."""

from __future__ import annotations

import json

import streamlit as st

from .. import session, ui


def _go_to_context() -> None:
    session.set_stage(session.STAGES[1])


def _reuse_query(query: str) -> None:
    st.session_state[session.QUERY] = query
    session.clear_preview()
    session.set_stage(session.STAGES[1])


def render() -> None:
    """Render the trace selector, summary, diffs, timeline, and raw views."""
    st.subheader("Inspect the trace")
    st.caption(
        "Every run is immutable. Compare its configuration with the current one "
        "and inspect the exact messages, steps, and raw JSON."
    )

    traces = st.session_state.get(session.TRACES, [])
    if not traces:
        ui.render_empty_state(
            "No traces yet",
            "Run the harness in Context → Run to record your first trace.",
            "Go to Context",
            _go_to_context,
        )
        return

    trace_ids = [trace.id for trace in traces]
    selected_id = st.session_state.get(session.SELECTED_TRACE_ID)
    if selected_id not in trace_ids:
        selected_id = traces[-1].id
        st.session_state[session.SELECTED_TRACE_ID] = selected_id

    selected_id = st.selectbox(
        "Run",
        trace_ids,
        key=session.SELECTED_TRACE_ID,
        format_func=lambda trace_id: ui.trace_label(
            session.trace_by_id(trace_id) or traces[-1]
        ),
    )
    trace = session.trace_by_id(selected_id) or traces[-1]

    st.caption(f"Query · {trace.query}")
    ui.render_run_summary(trace)
    st.caption(
        f"Started {trace.started_at.isoformat(timespec='seconds')} · "
        f"Ended {trace.ended_at.isoformat(timespec='seconds')}"
    )

    with st.expander("Configuration", icon=":material/tune:"):
        st.json(trace.config.to_dict())
        st.markdown("**Diff against the current configuration**")
        ui.render_config_diff(trace.config, session.config_from_state())

    with st.expander("Context snapshot", icon=":material/visibility:"):
        ui.render_context_snapshot(trace.context, compact=True)

    st.subheader("Step timeline")
    filter_options = ["All", "Model", "Tool", "Error", "Stop"]
    if st.session_state.get("trace_steps_filter") not in filter_options:
        st.session_state["trace_steps_filter"] = "All"
    kind_filter = st.segmented_control(
        "Show",
        filter_options,
        key="trace_steps_filter",
        required=True,
    )
    ui.render_timeline(trace.steps, kind_filter or "All")

    with st.expander("Raw messages", icon=":material/code:"):
        st.json(trace.messages)

    raw = json.dumps(trace.to_dict(), indent=2, default=str)
    with st.expander("Raw trace JSON", icon=":material/terminal:"):
        st.code(raw, language="json")

    st.download_button(
        "Download trace JSON",
        data=raw,
        file_name=f"{trace.id}.json",
        mime="application/json",
    )
    st.button(
        "Reuse query",
        icon=":material/replay:",
        on_click=_reuse_query,
        args=(trace.query,),
    )
