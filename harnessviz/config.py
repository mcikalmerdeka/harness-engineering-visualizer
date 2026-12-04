"""Application paths, constants, and secret lookup."""

from __future__ import annotations

import logging
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ASSETS_DIR = PROJECT_ROOT / "assets"
LOG_DIR = PROJECT_ROOT / "logs"
FAISS_INDEX_PATH = PROJECT_ROOT / "faiss_index_store"

PDF_PATH = DATA_DIR / "Product Strategy & Decision Handbook — Atlas Pay.pdf"
SOURCE_NAME = PDF_PATH.name

EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

logger = logging.getLogger(__name__)


def get_secret(name: str) -> str | None:
    """Read a secret from the environment, then Streamlit secrets.

    Environment variables win so local ``.env`` files keep working. The
    Streamlit fallback supports Community Cloud deployments without logging
    the value.
    """
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st
    except Exception:  # noqa: BLE001 - Streamlit is optional outside the app
        return None

    secrets = getattr(st, "secrets", None)
    if secrets is None:
        return None

    try:
        secret = secrets[name]
    except Exception:  # noqa: BLE001 - Streamlit raises several secret errors
        return None
    return str(secret) if secret else None


def get_api_key(env_name: str = "OPENAI_API_KEY") -> str | None:
    """Return the provider API key without caching it at import time."""
    return get_secret(env_name)
