from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from harnessviz import context as context_module
from harnessviz import models, session
from harnessviz import tools as tool_module
from harnessviz.config import FAISS_INDEX_PATH
from harnessviz.knowledge import index_fingerprint
from tests.conftest import FakeModel, make_ai_message, make_config, make_trace

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def test_app_boots_without_exception():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Harness Engineering Visualizer"


def test_configure_stage_renders_controls():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[0]
    app.run()
    assert not app.exception
    assert any(field.label == "System prompt" for field in app.text_area)
    assert app.toggle
    assert app.slider


def test_sidebar_has_reset_action():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    assert any(button.label == "Reset session" for button in app.button)

def test_context_stage_renders_empty_state():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[1]
    app.run()
    assert not app.exception
    assert any(button.label == "Preview context" for button in app.button)


def test_context_preview_with_rag_disabled_stores_snapshot():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[1]
    app.session_state[session.RAG_ENABLED] = False
    app.session_state[session.QUERY] = "What is STAM?"
    app.run()

    preview = next(button for button in app.button if button.label == "Preview context")
    preview.click().run()

    assert not app.exception
    assert app.session_state[session.PREVIEW] is not None
    assert app.session_state[session.PREVIEW].query == "What is STAM?"


def test_context_stale_preview_warns():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[1]
    app.session_state[session.RAG_ENABLED] = False
    app.session_state[session.QUERY] = "What is STAM?"
    config = make_config(rag_enabled=False)
    app.session_state[session.PREVIEW] = context_module.build_snapshot(
        "Old query", config, [], [], []
    )
    app.session_state[session.PREVIEW_SIGNATURE] = "stale"
    app.run()

    assert not app.exception
    assert any("stale" in warning.value.lower() for warning in app.warning)


def seed_preview(app, query="What is STAM?"):
    config = make_config(
        rag_enabled=False,
        enabled_tools=("calculate_metric", "get_current_time"),
    )
    app.session_state[session.EFFORT] = config.effort
    app.session_state[session.SYSTEM_PROMPT] = config.system_prompt
    app.session_state[session.MEMORY_MAX] = config.memory_max_messages
    app.session_state[session.RAG_ENABLED] = config.rag_enabled
    app.session_state[session.RAG_TOP_K] = config.rag_top_k
    app.session_state[session.MAX_STEPS] = config.max_steps
    app.session_state[session.TIMEOUT_SECONDS] = config.timeout_seconds
    app.session_state[session.TOOL_ERROR_POLICY] = "Stop"
    for name in tool_module.TOOLS:
        app.session_state[session.tool_state_key(name)] = name in config.enabled_tools
    app.session_state[session.QUERY] = query

    snapshot = context_module.build_snapshot(query, config, [], [], [])
    app.session_state[session.PREVIEW] = snapshot
    app.session_state[session.PREVIEW_SIGNATURE] = context_module.preview_signature(
        config, query, [], index_fingerprint(FAISS_INDEX_PATH)
    )
    return snapshot


def test_run_stage_without_preview_shows_context_action():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[2]
    app.run()
    assert not app.exception
    assert any(button.label == "Go to Context" for button in app.button)


def test_run_stage_shows_preview_and_run_button():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    seed_preview(app)
    app.session_state[session.STAGE] = session.STAGES[2]
    app.run()
    assert not app.exception
    assert any(button.label == "Run harness" for button in app.button)


def test_run_missing_key_shows_setup_card(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    seed_preview(app)
    app.session_state[session.STAGE] = session.STAGES[2]
    app.run()
    assert not app.exception
    assert any("OPENAI_API_KEY" in error.value for error in app.error)


def test_run_executes_preview_with_fake_model(monkeypatch):
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    seed_preview(app)
    app.session_state[session.STAGE] = session.STAGES[2]
    monkeypatch.setattr(
        models,
        "build_language_model",
        lambda *args, **kwargs: FakeModel([make_ai_message("STAM is 250.")]),
    )

    app.run()
    run_button = next(button for button in app.button if button.label == "Run harness")
    run_button.click().run()

    assert not app.exception
    traces = app.session_state[session.TRACES]
    assert len(traces) == 1
    assert traces[-1].stop_reason == "final_answer"
    assert traces[-1].final_answer == "STAM is 250."
    assert len(app.session_state[session.MESSAGES]) == 2


def seed_trace(app):
    trace = make_trace()
    app.session_state[session.TRACES] = [trace]
    app.session_state[session.SELECTED_TRACE_ID] = trace.id
    return trace


def test_trace_stage_empty_state():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[3]
    app.run()
    assert not app.exception
    assert any(button.label == "Go to Context" for button in app.button)


def test_trace_stage_renders_seeded_trace():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    trace = seed_trace(app)
    app.session_state[session.STAGE] = session.STAGES[3]
    app.run()
    assert not app.exception
    assert app.selectbox
    assert any(trace.query in caption.value for caption in app.caption)
    assert any(button.label == "Download trace JSON" for button in app.download_button)


def test_trace_reuse_query_switches_stage():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    trace = seed_trace(app)
    app.session_state[session.STAGE] = session.STAGES[3]
    app.run()

    reuse = next(button for button in app.button if button.label == "Reuse query")
    reuse.click().run()

    assert app.session_state[session.STAGE] == session.STAGES[1]
    assert app.session_state[session.QUERY] == trace.query
    assert app.session_state[session.PREVIEW] is None


def test_chat_follow_up_records_second_trace(monkeypatch):
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    seed_preview(app)
    app.session_state[session.STAGE] = session.STAGES[2]
    responses = ["First answer.", "Second answer."]

    def fake_model(*args, **kwargs):
        return FakeModel([make_ai_message(responses.pop(0))])

    monkeypatch.setattr(models, "build_language_model", fake_model)

    app.run()
    run_button = next(button for button in app.button if button.label == "Run harness")
    run_button.click().run()
    assert len(app.session_state[session.TRACES]) == 1

    app.chat_input[0].set_value("What does that mean for retention?").run()

    traces = app.session_state[session.TRACES]
    assert len(traces) == 2
    assert traces[-1].context.history_included == 2
    assert app.session_state[session.MESSAGES][-1]["content"] == "Second answer."


def test_app_boots_without_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Harness Engineering Visualizer"


def test_context_preview_ignores_surrounding_whitespace():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[1]
    app.session_state[session.RAG_ENABLED] = False
    app.session_state[session.QUERY] = "What is STAM? "
    app.run()

    preview = next(button for button in app.button if button.label == "Preview context")
    preview.click().run()

    assert not app.exception
    assert not any("stale" in warning.value.lower() for warning in app.warning)


def test_context_missing_index_shows_setup(monkeypatch):
    from harnessviz.views import context as context_view

    def fail(*args, **kwargs):
        raise FileNotFoundError("FAISS index not found")

    monkeypatch.setattr(context_view.runtime, "get_knowledge_base", fail)
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state[session.STAGE] = session.STAGES[1]
    app.session_state[session.RAG_ENABLED] = True
    app.session_state[session.QUERY] = "What is STAM?"
    app.run()

    preview = next(button for button in app.button if button.label == "Preview context")
    preview.click().run()

    assert not app.exception
    assert any("FAISS index" in error.value for error in app.error)


def test_run_preview_survives_query_widget_cleanup():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    seed_preview(app)
    app.session_state[session.QUERY] = ""
    app.session_state[session.STAGE] = session.STAGES[2]
    app.run()

    assert not app.exception
    assert not any("stale" in warning.value.lower() for warning in app.warning)
    assert any(button.label == "Run harness" for button in app.button)


def test_context_preview_restores_query_after_widget_cleanup():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    seed_preview(app)
    app.session_state[session.QUERY] = ""
    app.session_state[session.STAGE] = session.STAGES[1]
    app.run()

    assert not app.exception
    assert app.session_state[session.QUERY] == "What is STAM?"
    assert not any("stale" in warning.value.lower() for warning in app.warning)
