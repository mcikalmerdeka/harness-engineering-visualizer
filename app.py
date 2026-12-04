"""Harness Engineering Visualizer — Streamlit entry point."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from harnessviz import session, ui
from harnessviz.config import FAISS_INDEX_PATH
from harnessviz.knowledge import index_fingerprint
from harnessviz.logging_config import setup_logger
from harnessviz.views import about, configure, context, run, trace

load_dotenv()
setup_logger()

st.set_page_config(
    page_title="Harness Engineering Visualizer",
    page_icon=":material/hub:",
    layout="wide",
)

session.init_session_state()


@st.dialog("Reset session")
def confirm_reset() -> None:
    """Confirm the full session reset."""
    st.warning(
        "This clears the context preview, traces, chat transcript, and cached "
        "index for this session."
    )
    left, right = st.columns(2)
    if left.button("Reset everything", type="primary", width="stretch"):
        session.reset_session()
        st.rerun()
    if right.button("Cancel", width="stretch"):
        st.rerun()


def render_sidebar() -> None:
    """Render session-level information and the About panel."""
    with st.sidebar:
        st.markdown(":material/hub: **Harness Engineering Visualizer**")
        st.caption("See what the model sees, what it can do, and what happens next.")
        st.caption("An agent harness, end to end: context, tools, loop, and trace.")

        st.space("small")
        st.markdown("**Session**")
        st.caption(f"Model · GPT-6 Luna · {st.session_state[session.EFFORT]}")
        st.caption(f"Traces · {len(st.session_state.get(session.TRACES, []))}")
        turns = len(st.session_state.get(session.MESSAGES, [])) // 2
        st.caption(f"Chat turns · {turns}")

        st.space("small")
        if st.button(
            "Reset session",
            icon=":material/restart_alt:",
            type="tertiary",
            width="stretch",
        ):
            confirm_reset()

        with st.expander("About", icon=":material/info:"):
            about.render()


render_sidebar()

st.title("Harness Engineering Visualizer")
st.caption("See what the model sees, what it can do, and what happens next.")

traces = st.session_state.get(session.TRACES, [])
chat_turns = len(st.session_state.get(session.MESSAGES, [])) // 2
ui.render_header_badges(
    st.session_state[session.EFFORT],
    index_fingerprint(FAISS_INDEX_PATH) != "missing",
    session.latest_trace(),
    len(traces),
    chat_turns,
)

st.space("small")
stage = st.segmented_control(
    "Pipeline stage",
    session.STAGES,
    key=session.STAGE,
    required=True,
    label_visibility="collapsed",
)
stage = stage or session.STAGES[0]

if stage == session.STAGES[0]:
    configure.render()
elif stage == session.STAGES[1]:
    context.render()
elif stage == session.STAGES[2]:
    run.render()
else:
    trace.render()

st.caption("Session-only traces · GPT-6 Luna · FAISS + AtlasPay handbook")
