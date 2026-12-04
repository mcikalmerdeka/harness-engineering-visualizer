"""About panel for the sidebar."""

from __future__ import annotations

import streamlit as st

_SOURCE_URL = (
    "https://github.com/mcikalmerdeka/context-engineering-visualizer/blob/main/"
    "data/Product%20Strategy%20%26%20Decision%20Handbook%20%E2%80%94%20Atlas%20Pay.pdf"
)


def render() -> None:
    """Render definitions, the harness equation, model card, and limitations."""
    st.markdown("**What is harness engineering?**")
    st.markdown(
        "Context engineering decides what enters the model's context window. "
        "Harness engineering designs the whole runtime around the model: what it "
        "sees, what it can do, how observations return, what limits apply, and how "
        "the run is observed."
    )
    st.markdown(
        "A harness is **context + tools + loop + state + limits + observability**. "
        "This app keeps every layer visible."
    )

    st.markdown("**Four stages**")
    st.markdown(
        "1. **Configure** — prompt, effort, tools, memory, retrieval, and limits.\n"
        "2. **Context** — the exact messages and tool schemas before inference.\n"
        "3. **Run** — the model/tool loop, observations, and stop reason.\n"
        "4. **Trace** — the immutable record of any completed run."
    )

    st.markdown("**Model card**")
    st.markdown(
        "- **GPT-6 Luna** · `gpt-6-luna` (OpenAI)\n"
        "- **Reasoning effort** · None / Low / Medium / High; default Low\n"
        "- **API** · Responses API; no temperature\n"
        "- **Embeddings** · OpenAI `text-embedding-3-small`\n"
        "- **Retrieval** · FAISS over the AtlasPay handbook\n"
        "- **Tools** · `calculate_metric`, `get_current_time`"
    )

    st.markdown("**Limitations**")
    st.markdown(
        "- Traces live only for the current browser session.\n"
        "- The tool allowlist is a policy simulation, not a sandbox.\n"
        "- Responses are not streamed; the trace appears when the run ends.\n"
        "- Token estimates are labeled; provider usage is reported separately.\n"
        "- Answers can be wrong; the trace shows the evidence."
    )

    st.markdown("**Source document**")
    st.markdown(f"[AtlasPay Product Strategy & Decision Handbook]({_SOURCE_URL})")

    st.markdown("**Author**")
    st.markdown(
        "Developed by **Muhammad Cikal Merdeka**\n\n"
        "[Email](mailto:mcikalmerdeka@gmail.com) · "
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)"
    )
