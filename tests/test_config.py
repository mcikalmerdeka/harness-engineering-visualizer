import logging

from harnessviz import config


def test_configured_pdf_exists():
    assert config.PDF_PATH.exists()
    assert config.PDF_PATH.name == "Product Strategy & Decision Handbook — Atlas Pay.pdf"


def test_paths_resolve_under_project_root():
    assert config.DATA_DIR == config.PROJECT_ROOT / "data"
    assert config.FAISS_INDEX_PATH == config.PROJECT_ROOT / "faiss_index_store"


def test_get_api_key_prefers_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    assert config.get_api_key() == "env-key"


def test_get_api_key_returns_none_when_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert config.get_api_key() is None


def test_setup_logger_is_idempotent():
    from harnessviz.logging_config import setup_logger

    first = setup_logger("test-logger")
    handler_count = len(first.handlers)
    second = setup_logger("test-logger")
    assert first is second
    assert len(second.handlers) == handler_count
    assert second.level == logging.INFO
