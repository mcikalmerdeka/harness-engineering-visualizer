import pytest
from langchain_core.documents import Document

from harnessviz.knowledge import (
    KnowledgeBase,
    index_fingerprint,
    normalize_source,
    page_label,
)


def test_normalize_source_strips_absolute_path():
    source = r"D:\Cikal Data Lab\context-engineering-visualizer\data\handbook.pdf"
    assert normalize_source(source) == "handbook.pdf"
    assert normalize_source(None) == "Unknown source"


def test_page_label_prefers_pdf_label():
    assert page_label({"page": 2, "page_label": "3"}) == "3"
    assert page_label({"page": 2}) == "3"
    assert page_label({}) is None


def test_index_fingerprint_missing(tmp_path):
    assert index_fingerprint(tmp_path) == "missing"


def test_index_fingerprint_ready(tmp_path):
    (tmp_path / "index.faiss").write_bytes(b"faiss")
    (tmp_path / "index.pkl").write_bytes(b"pkl")
    fingerprint = index_fingerprint(tmp_path)
    assert fingerprint.startswith("ready:")


def test_missing_index_raises_without_building(tmp_path):
    with pytest.raises(FileNotFoundError):
        KnowledgeBase(
            pdf_path=tmp_path / "missing.pdf",
            index_path=tmp_path / "missing-index",
            embeddings=object(),
        )


def test_retrieve_maps_documents_to_structured_chunks():
    class FakeStore:
        def similarity_search_with_score(self, query, k):
            assert query == "STAM"
            assert k == 2
            return [
                (
                    Document(
                        page_content="STAM definition",
                        metadata={
                            "source": r"D:\notes\handbook.pdf",
                            "page": 2,
                            "page_label": "3",
                        },
                    ),
                    0.25,
                )
            ]

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb.top_k = 2
    kb.vectorstore = FakeStore()

    chunks = kb.retrieve("STAM")

    assert len(chunks) == 1
    assert chunks[0].rank == 1
    assert chunks[0].page_label == "3"
    assert chunks[0].source == "handbook.pdf"
    assert chunks[0].distance == 0.25


def test_normalize_source_handles_windows_path_on_posix(monkeypatch):
    from pathlib import PurePosixPath

    import harnessviz.knowledge as knowledge

    monkeypatch.setattr(knowledge, "Path", PurePosixPath)
    assert knowledge.normalize_source(r"D:\notes\handbook.pdf") == "handbook.pdf"


def test_normalize_source_handles_posix_path():
    assert normalize_source("/var/data/handbook.pdf") == "handbook.pdf"
