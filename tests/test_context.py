from harnessviz.context import build_snapshot, format_context_text, preview_signature
from tests.conftest import make_chunk, make_config


def test_snapshot_contains_exact_messages_and_layers():
    config = make_config(rag_enabled=True)
    chunk = make_chunk()
    snapshot = build_snapshot(
        "What is STAM?",
        config,
        history=[],
        chunks=[chunk],
        tool_schemas=[],
    )

    assert [message["role"] for message in snapshot.messages] == ["system", "user"]
    assert snapshot.messages[0]["content"] == config.system_prompt
    assert "Document context" in snapshot.messages[-1]["content"]
    assert chunk.text in snapshot.messages[-1]["content"]
    assert snapshot.messages[-1]["content"].endswith("What is STAM?")
    assert sum(layer.tokens for layer in snapshot.layers) == snapshot.total_tokens
    assert snapshot.estimated is True


def test_history_is_windowed_and_truncation_is_recorded():
    config = make_config(memory_max_messages=2)
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    snapshot = build_snapshot("next", config, history, [], [])

    assert snapshot.history_included == 2
    assert snapshot.history_dropped == 2
    history_layer = next(layer for layer in snapshot.layers if layer.name == "Conversation history")
    assert "dropped" in (history_layer.note or "").lower()


def test_rag_disabled_omits_document_context():
    config = make_config(rag_enabled=False)
    snapshot = build_snapshot("What is STAM?", config, [], [make_chunk()], [])
    assert "Document context" not in snapshot.messages[-1]["content"]
    retrieved_layer = next(layer for layer in snapshot.layers if layer.name == "Retrieved knowledge")
    assert retrieved_layer.included is False
    assert retrieved_layer.tokens == 0


def test_empty_retrieval_is_stated_without_fabricating_chunks():
    config = make_config(rag_enabled=True)
    snapshot = build_snapshot("What is STAM?", config, [], [], [])
    assert "No relevant chunks were retrieved." in snapshot.messages[-1]["content"]


def test_tool_schema_layer_is_excluded_when_tools_are_disabled():
    config = make_config(rag_enabled=False)
    snapshot = build_snapshot("q", config, [], [], [])
    tools_layer = next(layer for layer in snapshot.layers if layer.name == "Tool schemas")
    assert tools_layer.included is False
    assert tools_layer.tokens == 0


def test_preview_signature_changes_with_query_config_history_and_index():
    config = make_config(rag_enabled=False)
    first = preview_signature(config, "q1", [], "missing")
    assert first == preview_signature(config, "q1", [], "missing")
    assert first != preview_signature(config, "q2", [], "missing")
    assert first != preview_signature(config, "q1", [{"role": "user", "content": "x"}], "missing")
    assert first != preview_signature(config, "q1", [], "ready:1:2:3:4")
    assert first != preview_signature(
        make_config(rag_enabled=False, max_steps=5),
        "q1",
        [],
        "missing",
    )


def test_format_context_text_includes_source_and_page():
    text = format_context_text([make_chunk()])
    assert "Product Strategy & Decision Handbook - Atlas Pay.pdf" in text
    assert "page 3" in text
