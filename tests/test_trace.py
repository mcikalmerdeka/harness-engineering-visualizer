import json
import re

from langchain_core.messages import AIMessage, HumanMessage

from harnessviz.trace import (
    TokenUsage,
    add_usage,
    estimate_tokens,
    message_text,
    message_to_trace_dict,
    new_run_id,
    usage_from_response,
)
from tests.conftest import make_trace


def test_trace_serializes_to_json():
    trace = make_trace()
    payload = trace.to_dict()
    assert payload["stop_reason"] == "final_answer"
    assert payload["started_at"].endswith("+00:00") or "T" in payload["started_at"]
    assert json.dumps(payload)


def test_message_text_joins_responses_api_blocks():
    message = AIMessage(
        content=[
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "world"},
            {"type": "function_call", "name": "calculate_metric"},
        ]
    )
    assert message_text(message) == "Hello\nworld"


def test_message_text_handles_plain_strings():
    assert message_text(AIMessage(content="Done")) == "Done"


def test_usage_from_response_prefers_provider_metadata():
    class Response:
        usage_metadata = {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "output_token_details": {"reasoning": 5},
        }

    usage = usage_from_response(Response(), [], "")
    assert usage == TokenUsage(100, 20, 120, reasoning_tokens=5, estimated=False)


def test_usage_from_response_estimates_when_missing():
    class Response:
        usage_metadata = None
        response_metadata = {}

    usage = usage_from_response(
        Response(),
        [HumanMessage(content="x" * 40)],
        "y" * 40,
    )
    assert usage.estimated is True
    assert usage.total_tokens > 0


def test_add_usage_accumulates_and_marks_estimates():
    total = add_usage(
        TokenUsage(10, 5, 15, estimated=False),
        TokenUsage(20, 10, 30, estimated=True),
    )
    assert total == TokenUsage(30, 15, 45, estimated=True)


def test_new_run_id_is_unique_and_readable():
    first = new_run_id()
    second = new_run_id()
    assert first != second
    assert re.fullmatch(r"run-\d{8}-\d{6}-[0-9a-f]{8}", first)


def test_estimate_tokens_is_positive():
    assert estimate_tokens("hello world") > 0


def test_message_to_trace_dict_preserves_role_and_content():
    payload = message_to_trace_dict(HumanMessage(content="hello"))
    assert payload["type"] == "human"
    assert "hello" in json.dumps(payload)


def test_message_text_ignores_non_text_blocks():
    message = AIMessage(
        content=[
            {"type": "reasoning", "text": "hidden reasoning"},
            {"type": "text", "text": "visible answer"},
        ]
    )
    assert message_text(message) == "visible answer"
