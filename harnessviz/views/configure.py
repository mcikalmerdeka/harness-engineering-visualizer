"""Stage 1: configure the harness."""

from __future__ import annotations

import streamlit as st

from .. import session, tools, ui
from ..config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, FAISS_INDEX_PATH, PDF_PATH
from ..knowledge import KnowledgeBase, index_fingerprint
from ..models import EFFORT_LEVELS, MissingAPIKeyError
from ..prompts import DEFAULT_SYSTEM_PROMPT
from ..trace import estimate_tokens


def _reset_prompt() -> None:
    st.session_state[session.SYSTEM_PROMPT] = DEFAULT_SYSTEM_PROMPT


def _rebuild_index() -> None:
    if not PDF_PATH.exists():
        st.error(f"Source PDF not found: {PDF_PATH}")
        return

    try:
        with st.status("Rebuilding the FAISS index…", expanded=True) as status:
            status.update(label="Loading the PDF and embedding chunks…")
            knowledge = KnowledgeBase(
                pdf_path=PDF_PATH,
                index_path=FAISS_INDEX_PATH,
                embedding_model=EMBEDDING_MODEL,
                recreate_index=True,
            )
            status.update(
                label=f"Indexed {knowledge.chunk_count} chunks",
                state="complete",
            )
        from .. import runtime

        runtime.clear_caches()
        session.clear_preview()
        st.toast(f"Index rebuilt with {knowledge.chunk_count} chunks.")
        st.rerun()
    except MissingAPIKeyError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - surface setup failures in the UI
        st.error(f"Could not rebuild the index: {exc}")


def _render_model_card() -> None:
    with st.container(border=True):
        st.subheader("Model")
        st.badge("GPT-6 Luna", icon=":material/model_training:", color="blue")
        st.caption("OpenAI · `gpt-6-luna` · Responses API")
        st.segmented_control(
            "Reasoning effort",
            EFFORT_LEVELS,
            key=session.EFFORT,
            required=True,
        )
        st.caption("Higher effort is slower and costs more. No temperature is sent.")


def _render_prompt_card() -> None:
    with st.container(border=True):
        st.subheader("System prompt")
        st.text_area("System prompt", key=session.SYSTEM_PROMPT, height=180)
        st.button(
            "Reset to default",
            icon=":material/restart_alt:",
            type="tertiary",
            on_click=_reset_prompt,
        )
        prompt = str(st.session_state.get(session.SYSTEM_PROMPT, ""))
        st.caption(f"~{ui.format_tokens(estimate_tokens(prompt))} estimated tokens")


def _render_memory_card() -> None:
    with st.container(border=True):
        st.subheader("Memory")
        st.slider(
            "History window (messages)",
            min_value=2,
            max_value=12,
            step=2,
            key=session.MEMORY_MAX,
        )
        st.caption(
            "Applies to chat follow-ups. Older messages are dropped and recorded "
            "in the trace."
        )


def _render_tools_card() -> None:
    with st.container(border=True):
        st.subheader("Tools")
        for name, selected_tool in tools.TOOLS.items():
            st.toggle(
                name,
                key=session.tool_state_key(name),
                help=selected_tool.description,
            )
            with st.expander(f"{name} schema"):
                st.json(tools.tool_schema(selected_tool))
        st.caption(
            "Allowlist simulation, not a security boundary. Disabled tools are "
            "not bound to the model."
        )


def _render_retrieval_card() -> None:
    with st.container(border=True):
        st.subheader("Retrieval")
        st.toggle("Use FAISS retrieval", key=session.RAG_ENABLED)
        st.slider(
            "Top results",
            min_value=1,
            max_value=6,
            key=session.RAG_TOP_K,
            disabled=not bool(st.session_state.get(session.RAG_ENABLED, True)),
        )
        ready = index_fingerprint(FAISS_INDEX_PATH) != "missing"
        st.badge(
            "Index ready" if ready else "No index",
            icon=":material/database:",
            color="green" if ready else "orange",
        )
        st.caption(f"{PDF_PATH.name} · chunk {CHUNK_SIZE} / overlap {CHUNK_OVERLAP}")

        with st.expander("Rebuild index"):
            st.caption(
                "Re-embeds the PDF with `text-embedding-3-small`. Needs an API key "
                "and may take a minute."
            )
            if st.button(
                "Rebuild FAISS index",
                icon=":material/refresh:",
                width="stretch",
            ):
                _rebuild_index()


def _render_limits_card() -> None:
    with st.container(border=True):
        st.subheader("Limits and policy")
        st.slider(
            "Max model calls",
            min_value=1,
            max_value=8,
            key=session.MAX_STEPS,
        )
        st.slider(
            "Timeout (seconds)",
            min_value=30,
            max_value=300,
            step=30,
            key=session.TIMEOUT_SECONDS,
        )
        st.segmented_control(
            "Tool-error policy",
            ["Stop", "Continue"],
            key=session.TOOL_ERROR_POLICY,
            required=True,
        )
        st.caption(
            "Stop ends the run on a tool failure; Continue sends the error back "
            "to the model."
        )


def render() -> None:
    """Render the harness configuration stage."""
    st.subheader("Configure the harness")
    st.caption(
        "These choices apply to the next run. Recorded traces keep their "
        "original configuration."
    )

    config = session.config_from_state()
    with st.container(horizontal=True):
        st.badge(f"GPT-6 Luna · {config.effort}", icon=":material/model_training:", color="blue")
        st.badge(
            f"{len(config.enabled_tools)} tools",
            icon=":material/build:",
            color="violet",
        )
        st.badge(
            "Retrieval on" if config.rag_enabled else "Retrieval off",
            icon=":material/search:",
            color="green" if config.rag_enabled else "gray",
        )
        st.badge(
            f"{config.max_steps} model calls max",
            icon=":material/stairs:",
            color="orange",
        )

    left, right = st.columns(2)
    with left:
        _render_model_card()
        _render_prompt_card()
        _render_memory_card()
    with right:
        _render_tools_card()
        _render_retrieval_card()
        _render_limits_card()

    st.caption(
        "Changing a setting marks the Context preview stale; re-preview before "
        "a single run."
    )
