"""Maintenance script for rebuilding the tracked FAISS index."""

from __future__ import annotations

from dotenv import load_dotenv

from harnessviz.config import FAISS_INDEX_PATH, PDF_PATH
from harnessviz.knowledge import KnowledgeBase
from harnessviz.logging_config import setup_logger

load_dotenv()


def main() -> None:
    """Rebuild the index from the AtlasPay handbook and show a sample search."""
    setup_logger("rebuild_index")
    knowledge = KnowledgeBase(
        pdf_path=PDF_PATH,
        index_path=FAISS_INDEX_PATH,
        recreate_index=True,
    )
    print(f"Indexed {knowledge.chunk_count} chunks from {PDF_PATH.name}")

    chunks = knowledge.retrieve("What is STAM?", k=3)
    print(f"\nSample retrieval: {len(chunks)} chunks")
    for chunk in chunks:
        location = f"page {chunk.page_label}" if chunk.page_label else "unknown page"
        print(f"\n[{chunk.rank}] {chunk.source} · {location} · distance {chunk.distance:.4f}")
        print(chunk.text[:400])


if __name__ == "__main__":
    main()
