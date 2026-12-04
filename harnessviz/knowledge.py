"""FAISS knowledge base with structured, UI-friendly retrieval results."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL
from .models import build_embeddings
from .trace import RetrievedChunk

logger = logging.getLogger(__name__)

_INDEX_FILES = ("index.faiss", "index.pkl")


def normalize_source(source: str | None) -> str:
    """Strip a source path on either Windows or POSIX, regardless of host OS."""
    if not source:
        return "Unknown source"
    normalized = str(source).replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1]
    return name or "Unknown source"


def page_label(metadata: Mapping[str, Any]) -> str | None:
    """Return the PDF's human page label, falling back to a 1-based page."""
    label = metadata.get("page_label")
    if label is not None and str(label).strip():
        return str(label)
    page = metadata.get("page")
    if page is None:
        return None
    try:
        return str(int(page) + 1)
    except (TypeError, ValueError):
        return str(page)


def _index_exists(index_path: Path) -> bool:
    return all((index_path / name).exists() for name in _INDEX_FILES)


def index_fingerprint(index_path: Path) -> str:
    """Fingerprint the index files for preview staleness checks."""
    path = Path(index_path)
    if not _index_exists(path):
        return "missing"
    parts = ["ready"]
    for name in _INDEX_FILES:
        stat = (path / name).stat()
        parts.extend([str(stat.st_mtime_ns), str(stat.st_size)])
    return ":".join(parts)


class KnowledgeBase:
    """Load or rebuild the tracked FAISS index and retrieve structured chunks."""

    def __init__(
        self,
        pdf_path: Path,
        index_path: Path,
        embedding_model: str = EMBEDDING_MODEL,
        top_k: int = 3,
        recreate_index: bool = False,
        embeddings: Any | None = None,
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.index_path = Path(index_path)
        self.embedding_model = embedding_model
        self.top_k = top_k
        self._chunk_count = 0

        if not recreate_index and not _index_exists(self.index_path):
            raise FileNotFoundError(
                f"FAISS index not found at {self.index_path}. "
                "Run `uv run python -m scripts.rebuild_index` to build it."
            )

        self.embeddings = embeddings or build_embeddings()
        if recreate_index:
            self.vectorstore = self._build_index()
        else:
            logger.info("Loading FAISS index from %s", self.index_path)
            self.vectorstore = FAISS.load_local(
                str(self.index_path),
                self.embeddings,
                # The index is a trusted, tracked artifact built by this project.
                allow_dangerous_deserialization=True,
            )
            self._chunk_count = len(getattr(self.vectorstore, "docstore")._dict)

    @property
    def chunk_count(self) -> int:
        """Number of chunks currently loaded or built."""
        return self._chunk_count

    def _build_index(self) -> FAISS:
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        logger.info("Building FAISS index from %s", self.pdf_path)
        documents = PyPDFLoader(str(self.pdf_path)).load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", ", ", " ", ""],
        )
        chunks = splitter.split_documents(documents)
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        vectorstore.save_local(str(self.index_path))
        self._chunk_count = len(chunks)
        logger.info("Saved FAISS index with %s chunks to %s", len(chunks), self.index_path)
        return vectorstore

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        """Return ranked chunks with page, source, and FAISS distance."""
        limit = k or self.top_k
        results = self.vectorstore.similarity_search_with_score(query, k=limit)
        return [
            RetrievedChunk(
                rank=rank,
                text=document.page_content,
                page_label=page_label(document.metadata),
                source=normalize_source(document.metadata.get("source")),
                distance=float(score),
            )
            for rank, (document, score) in enumerate(results, start=1)
        ]
