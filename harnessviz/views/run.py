"""Stage 3: execute the harness and continue the conversation."""

from __future__ import annotations

import logging

import streamlit as st

from .. import context as context_module
from .. import models, runner, runtime, session, tools, ui
from ..config import EMBEDDING_MODEL, FAISS_INDEX_PATH, PDF_PATH, get_api_key
from ..knowledge import index_fingerprint
from ..models import MissingAPIKeyError
from ..trace import ContextSnapshot, RunTrace

logger = logging.getLogger(__name__)


def _assistant_content(trace: RunTrace) -> str:
    if trace.final_answer:
        return trace.final_answer
    if trace.stop_reason == "max_steps":
        return "The run reached the model-call limit before producing a final answer."
    if trace.stop_reason == "timeout":
        return "The run timed out before producing a final answer."
    if trace.stop_reason == "tool_error":
        return f"The run stopped because a tool failed: {trace.error or 'unknown error'}"
    if trace.stop_reason == "model_error":
        return f"The run stopped because the model call failed: {trace.error or 'unknown error'}"
    return "The run stopped before producing a final answer."


def _retrieve_chunks(config, query: str):
    if not config.rag_enabled:
        return []
    knowledge = runtime.get_knowledge_base(
        str(PDF_PATH),
        str(FAISS_INDEX_PATH),
        EMBEDDING_MODEL,
    )
    return knowledge.retrieve(query, config.rag_top_k)


def _run_snapshot(snapshot: ContextSnapshot) -> RunTrace:
    config = snapshot.config
    selected_tools = [
        tools.TOOLS[name] for name in config.enabled_tools if name in tools.TOOLS
    ]
    model = models.build_language_model(
        config.effort,
        config.timeout_seconds,
        selected_tools,
    )

    with st.status("Running the harness…", expanded=True) as status:
        status.update(label="Starting the loop…")

        def on_step(step) -> None:
            status.update(label=f"Step {step.index}: {step.title}")

        trace = runner.run_harness(snapshot, model, on_step=on_step)
        status.update(
            label=f"Run finished · {ui.stop_reason_label(trace.stop_reason)}",
            state="complete" if trace.stop_reason == "final_answer" else "error",
        )

    session.record_trace(trace)
    session.append_turn(snapshot.query, _assistant_content(trace), trace.id)
    session.clear_preview()
    return trace


def _preview_is_stale(snapshot: ContextSnapshot) -> bool:
    config = session.config_from_state()
    query = session.current_query(snapshot.query)
    current = context_module.preview_signature(
        config,
        query,
        session.history_for_context(),
        index_fingerprint(FAISS_INDEX_PATH),
    )
    return current != st.session_state.get(session.PREVIEW_SIGNATURE)


def _run_previewed() -> None:
    snapshot = st.session_state.get(session.PREVIEW)
    if snapshot is None:
        st.warning("Preview a query in Context before running the harness.")
        return
    if _preview_is_stale(snapshot):
        st.warning("The preview is stale. Preview again in Context before running.")
        return

    try:
        _run_snapshot(snapshot)
    except MissingAPIKeyError:
        ui.render_missing_key_card()
        return
    except Exception as exc:  # noqa: BLE001 - surface unexpected run failures
        logger.exception("Harness run failed")
        st.error(f"Run failed: {exc}")
        return
    st.rerun()


def _run_chat(prompt: str) -> None:
    config = session.config_from_state()
    try:
        chunks = _retrieve_chunks(config, prompt)
        snapshot = context_module.build_snapshot(
            prompt,
            config,
            session.history_for_context(),
            chunks,
            tools.tool_schemas(config.enabled_tools),
        )
        _run_snapshot(snapshot)
    except MissingAPIKeyError:
        ui.render_missing_key_card()
        return
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.caption("Open Configure → Retrieval → Rebuild index.")
        return
    except Exception as exc:  # noqa: BLE001 - surface chat failures
        logger.exception("Chat turn failed")
        st.error(f"Could not answer: {exc}")
        return
    st.rerun()


def _go_to_context() -> None:
    session.set_stage(session.STAGES[1])


def _view_trace(trace_id: str) -> None:
    session.select_trace(trace_id)
    session.set_stage(session.STAGES[3])


def _clear_chat() -> None:
    session.clear_chat()


def _render_preview_card(
    snapshot: ContextSnapshot,
    has_key: bool,
    stale: bool,
) -> None:
    config = snapshot.config
    with st.container(border=True):
        st.subheader("Previewed run")
        st.markdown(f"**{snapshot.query}**")
        with st.container(horizontal=True):
            st.badge(
                f"GPT-6 Luna · {config.effort}",
                icon=":material/model_training:",
                color="blue",
            )
            st.badge(
                "Retrieval on" if config.rag_enabled else "Retrieval off",
                icon=":material/search:",
                color="green" if config.rag_enabled else "gray",
            )
            st.badge(
                f"{len(config.enabled_tools)} tools",
                icon=":material/build:",
                color="violet",
            )
            st.badge(
                f"{config.max_steps} model calls max",
                icon=":material/stairs:",
                color="orange",
            )
            st.badge(
                f"{config.timeout_seconds:g}s timeout",
                icon=":material/timer:",
                color="gray",
            )
        st.caption(
            f"{ui.format_tokens(snapshot.total_tokens)} estimated tokens · "
            f"{len(snapshot.retrieval)} retrieved chunks"
        )

        if stale:
            st.warning(
                "The configuration, query, or chat history changed. Preview again "
                "before running."
            )
            st.button(
                "Preview again",
                icon=":material/arrow_back:",
                on_click=_go_to_context,
            )
            return

        if not has_key:
            ui.render_missing_key_card()
            return

        if st.button(
            "Run harness",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        ):
            _run_previewed()


def _render_latest_run(trace: RunTrace) -> None:
    st.subheader("Latest run")
    st.markdown(f"**{trace.query}**")
    ui.render_run_summary(trace)
    if trace.final_answer:
        st.markdown(trace.final_answer)
    else:
        st.warning(_assistant_content(trace))

    st.button(
        "Open full trace",
        icon=":material/open_in_new:",
        on_click=_view_trace,
        args=(trace.id,),
    )
    with st.expander("Step timeline", expanded=True):
        ui.render_timeline(trace.steps)


def _render_chat(config, has_key: bool, messages: list[dict], has_preview: bool) -> None:
    st.subheader("Continue the conversation")
    with st.container(horizontal=True):
        st.caption(
            f"Top {config.rag_top_k} · "
            f"{'RAG on' if config.rag_enabled else 'RAG off'} · "
            f"effort {config.effort}"
        )
        if messages:
            st.button(
                "Clear chat",
                icon=":material/delete_sweep:",
                type="tertiary",
                on_click=_clear_chat,
            )

    for index, message in enumerate(messages):
        role = str(message.get("role", "assistant"))
        with st.chat_message(role):
            st.markdown(str(message.get("content", "")))
            trace_id = message.get("trace_id")
            if role == "assistant" and trace_id:
                st.button(
                    "View trace",
                    key=f"view-trace-{index}-{trace_id}",
                    icon=":material/open_in_new:",
                    on_click=_view_trace,
                    args=(trace_id,),
                )

    if not messages:
        if has_preview:
            st.caption(
                "Run the previewed query to start the conversation. Follow-ups "
                "appear here with their own traces."
            )
        else:
            st.caption("Preview a query in Context to start a conversation.")
        return

    if not has_key:
        st.caption("Add OPENAI_API_KEY to continue chatting.")
        return

    if config.rag_enabled and index_fingerprint(FAISS_INDEX_PATH) == "missing":
        st.warning("Rebuild the FAISS index in Configure before chatting with retrieval.")
        return

    prompt = st.chat_input("Ask a follow-up about AtlasPay…")
    if prompt:
        _run_chat(prompt)


def render() -> None:
    """Render the run stage and conversation."""
    st.subheader("Run the harness")
    st.caption(
        "Execute the previewed context; every model and tool event becomes a "
        "trace step."
    )

    config = session.config_from_state()
    has_key = bool(get_api_key())
    preview = st.session_state.get(session.PREVIEW)
    messages = session.chat_messages()
    latest = session.latest_trace()

    if preview is None and not messages and latest is None:
        ui.render_empty_state(
            "Nothing to run yet",
            "Preview a query in Context to assemble the exact model input, then "
            "run it here.",
            "Go to Context",
            _go_to_context,
        )
        return

    if preview is not None:
        _render_preview_card(preview, has_key, _preview_is_stale(preview))

    if latest is not None:
        _render_latest_run(latest)

    _render_chat(config, has_key, messages, preview is not None)
