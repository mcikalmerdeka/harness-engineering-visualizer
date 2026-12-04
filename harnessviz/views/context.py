"""Stage 2: inspect the exact context before a run."""

from __future__ import annotations

import logging

import streamlit as st

from .. import context as context_module
from .. import runtime, session, tools, ui
from ..config import EMBEDDING_MODEL, FAISS_INDEX_PATH, PDF_PATH
from ..knowledge import index_fingerprint
from ..models import MissingAPIKeyError
from ..prompts import SCENARIOS

logger = logging.getLogger(__name__)


def _apply_scenario() -> None:
    label = st.session_state.get(session.SCENARIO)
    if not label:
        return
    queries = dict(SCENARIOS)
    st.session_state[session.QUERY] = queries.get(str(label), "")
    st.session_state[session.SCENARIO] = None
    session.clear_preview()


def _build_preview() -> None:
    config = session.config_from_state()
    query = str(st.session_state.get(session.QUERY, "")).strip()
    if not query:
        st.warning("Enter a query before previewing the context.")
        return

    chunks = []
    if config.rag_enabled:
        try:
            knowledge = runtime.get_knowledge_base(
                str(PDF_PATH),
                str(FAISS_INDEX_PATH),
                EMBEDDING_MODEL,
            )
            chunks = knowledge.retrieve(query, config.rag_top_k)
        except MissingAPIKeyError:
            session.clear_preview()
            ui.render_missing_key_card()
            return
        except FileNotFoundError as exc:
            session.clear_preview()
            st.error(str(exc))
            st.caption("Open Configure → Retrieval → Rebuild index.")
            return
        except Exception as exc:  # noqa: BLE001 - surface retrieval failures in the UI
            logger.exception("Context preview retrieval failed")
            session.clear_preview()
            st.error(f"Retrieval failed: {exc}")
            return

    schemas = tools.tool_schemas(config.enabled_tools)
    snapshot = context_module.build_snapshot(
        query,
        config,
        session.history_for_context(),
        chunks,
        schemas,
    )
    signature = context_module.preview_signature(
        config,
        query,
        session.history_for_context(),
        index_fingerprint(FAISS_INDEX_PATH),
    )
    st.session_state[session.PREVIEW] = snapshot
    st.session_state[session.PREVIEW_SIGNATURE] = signature
    st.rerun()


def _is_stale(snapshot) -> bool:
    config = session.config_from_state()
    query = session.current_query(snapshot.query)
    current = context_module.preview_signature(
        config,
        query,
        session.history_for_context(),
        index_fingerprint(FAISS_INDEX_PATH),
    )
    return current != st.session_state.get(session.PREVIEW_SIGNATURE)


def render() -> None:
    """Render the context composer and preview."""
    st.subheader("Inspect the context")
    st.caption(
        "Build the exact messages and tool schemas the model will receive before "
        "spending a model call."
    )

    config = session.config_from_state()
    with st.container(horizontal=True):
        st.badge(f"GPT-6 Luna · {config.effort}", icon=":material/model_training:", color="blue")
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

    snapshot = st.session_state.get(session.PREVIEW)
    if snapshot is not None and not str(st.session_state.get(session.QUERY, "")).strip():
        st.session_state[session.QUERY] = snapshot.query

    with st.container(border=True):
        st.text_input(
            "Query",
            key=session.QUERY,
            placeholder="Ask about AtlasPay strategy, metrics, or decisions…",
        )
        st.pills(
            "Scenario",
            [label for label, _ in SCENARIOS],
            key=session.SCENARIO,
            on_change=_apply_scenario,
            label_visibility="collapsed",
        )
        if st.button(
            "Preview context",
            type="primary",
            icon=":material/visibility:",
            width="stretch",
        ):
            _build_preview()
        st.caption(
            "The preview uses the exact query, current configuration, and any "
            "prior chat history."
        )

    if snapshot is None:
        ui.render_empty_state(
            "No context preview yet",
            "Write a query and preview the context to see the token budget, "
            "messages, retrieved chunks, and tool schemas.",
        )
        return

    stale = _is_stale(snapshot)
    if stale:
        st.warning(
            "The configuration, query, or chat history changed. This preview is "
            "stale; preview again before running."
        )
    else:
        with st.container(horizontal=True):
            st.badge("Preview current", icon=":material/check_circle:", color="green")
            st.badge(
                f"{ui.format_tokens(snapshot.total_tokens)} estimated tokens",
                icon=":material/calculate:",
                color="gray",
            )

    ui.render_context_snapshot(snapshot)

    if not stale:
        st.button(
            "Go to Run",
            type="primary",
            icon=":material/arrow_forward:",
            on_click=session.set_stage,
            args=(session.STAGES[2],),
        )
