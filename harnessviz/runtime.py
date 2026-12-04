"""Streamlit-cached resource accessors."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .knowledge import KnowledgeBase
from .models import build_embeddings


@st.cache_resource
def get_embeddings():
    """Load and cache the OpenAI embedding client."""
    return build_embeddings()


@st.cache_resource
def get_knowledge_base(
    pdf_path: str,
    index_path: str,
    embedding_model: str,
) -> KnowledgeBase:
    """Load and cache the FAISS knowledge base."""
    return KnowledgeBase(
        pdf_path=Path(pdf_path),
        index_path=Path(index_path),
        embedding_model=embedding_model,
        embeddings=get_embeddings(),
    )


def clear_caches() -> None:
    """Clear cached embeddings and knowledge base for a full reset."""
    get_embeddings.clear()
    get_knowledge_base.clear()
