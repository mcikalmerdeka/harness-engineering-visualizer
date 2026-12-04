from langchain_core.tools import tool

from harnessviz.runner import run_harness
from tests.conftest import FakeModel, make_ai_message, make_config, make_snapshot


def tool_call(name="calculate_metric", args=None, call_id="call_1"):
    return {
        "name": name,
        "args": args if args is not None else {"metric_name": "stam", "values": "125000, 500"},
        "id": call_id,
        "type": "tool_call",
    }


def test_final_only_run_records_model_and_stop():
    config = make_config(rag_enabled=False, enabled_tools=())
    snapshot = make_snapshot(config=config)
    model = FakeModel([make_ai_message("STAM is 250.")])
    trace = run_harness(snapshot, model)
    assert [step.kind for step in trace.steps] == ["model", "stop"]
    assert trace.stop_reason == "final_answer"
    assert trace.final_answer == "STAM is 250."


def test_responses_api_content_blocks_are_extracted():
    config = make_config(rag_enabled=False, enabled_tools=())
    model = FakeModel([
        make_ai_message([{"type": "text", "text": "Final answer in blocks."}])
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.final_answer == "Final answer in blocks."


def test_single_tool_call_runs_model_tool_model():
    config = make_config(rag_enabled=False, enabled_tools=("calculate_metric",))
    model = FakeModel([
        make_ai_message("", tool_calls=[tool_call()]),
        make_ai_message("STAM is 250.00."),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert [step.kind for step in trace.steps] == ["model", "tool", "model", "stop"]
    assert trace.stop_reason == "final_answer"
    assert "250.00" in trace.steps[1].tool_call.result
    assert any(message["type"] == "tool" for message in trace.messages)


def test_multiple_tool_calls_in_one_model_step():
    config = make_config(rag_enabled=False, enabled_tools=("calculate_metric", "get_current_time"))
    model = FakeModel([
        make_ai_message(
            "",
            tool_calls=[
                tool_call(),
                tool_call(name="get_current_time", args={}, call_id="call_2"),
            ],
        ),
        make_ai_message("Done."),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert [step.kind for step in trace.steps] == ["model", "tool", "tool", "model", "stop"]


def test_max_steps_stops_with_partial_trace():
    config = make_config(rag_enabled=False, max_steps=2, enabled_tools=("get_current_time",))
    model = FakeModel([
        make_ai_message("", tool_calls=[tool_call(name="get_current_time", args={}, call_id="c1")]),
        make_ai_message("", tool_calls=[tool_call(name="get_current_time", args={}, call_id="c2")]),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.stop_reason == "max_steps"
    assert sum(step.kind == "model" for step in trace.steps) == 2
    assert trace.final_answer is None


def test_timeout_before_model_call_records_stop():
    config = make_config(rag_enabled=False, timeout_seconds=1.0, enabled_tools=())
    clock = iter([0.0, 2.0]).__next__
    trace = run_harness(make_snapshot(config=config), FakeModel([]), clock=clock)
    assert trace.stop_reason == "timeout"
    assert sum(step.kind == "model" for step in trace.steps) == 0


def test_model_exception_records_model_error():
    config = make_config(rag_enabled=False, enabled_tools=())
    trace = run_harness(make_snapshot(config=config), FakeModel([RuntimeError("boom")]))
    assert trace.stop_reason == "model_error"
    assert trace.error == "boom"
    assert trace.steps[0].kind == "error"


def test_model_timeout_records_timeout_stop():
    config = make_config(rag_enabled=False, enabled_tools=())
    trace = run_harness(make_snapshot(config=config), FakeModel([TimeoutError("slow")]))
    assert trace.stop_reason == "timeout"
    assert any(step.kind == "error" for step in trace.steps)


@tool
def failing_tool() -> str:
    """Always fail."""
    raise RuntimeError("tool boom")


def test_tool_error_policy_continue_keeps_looping():
    config = make_config(
        rag_enabled=False,
        enabled_tools=("failing_tool",),
        tool_error_policy="continue",
    )
    model = FakeModel([
        make_ai_message("", tool_calls=[tool_call(name="failing_tool", args={}, call_id="c1")]),
        make_ai_message("Recovered."),
    ])
    trace = run_harness(
        make_snapshot(config=config),
        model,
        tool_registry={"failing_tool": failing_tool},
    )
    assert trace.stop_reason == "final_answer"
    assert any(step.kind == "error" for step in trace.steps)
    assert trace.final_answer == "Recovered."


def test_tool_error_policy_stop_ends_run():
    config = make_config(
        rag_enabled=False,
        enabled_tools=("failing_tool",),
        tool_error_policy="stop",
    )
    model = FakeModel([
        make_ai_message("", tool_calls=[tool_call(name="failing_tool", args={}, call_id="c1")]),
    ])
    trace = run_harness(
        make_snapshot(config=config),
        model,
        tool_registry={"failing_tool": failing_tool},
    )
    assert trace.stop_reason == "tool_error"
    assert trace.steps[-2].kind == "error"


def test_disabled_tool_call_records_error_and_stops():
    config = make_config(rag_enabled=False, enabled_tools=(), tool_error_policy="stop")
    model = FakeModel([
        make_ai_message("", tool_calls=[tool_call()]),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.stop_reason == "tool_error"
    assert "disabled" in (trace.steps[-2].error or "").lower()


def test_usage_accumulates_across_model_calls():
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    config = make_config(rag_enabled=False, enabled_tools=("get_current_time",))
    model = FakeModel([
        make_ai_message(
            "",
            tool_calls=[tool_call(name="get_current_time", args={}, call_id="c1")],
            usage=usage,
        ),
        make_ai_message("Done.", usage=usage),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.usage.prompt_tokens == 20
    assert trace.usage.completion_tokens == 10
    assert trace.usage.total_tokens == 30
    assert trace.usage.estimated is False


def test_on_step_receives_every_step():
    config = make_config(rag_enabled=False, enabled_tools=())
    seen = []
    trace = run_harness(
        make_snapshot(config=config),
        FakeModel([make_ai_message("Done.")]),
        on_step=seen.append,
    )
    assert len(seen) == len(trace.steps)


def invalid_call(name="calculate_metric", call_id="invalid_1"):
    return {
        "name": name,
        "args": '{"metric_name": "stam", ',
        "id": call_id,
        "error": "Malformed arguments",
        "type": "invalid_tool_call",
    }


def test_invalid_tool_call_policy_continue():
    config = make_config(
        rag_enabled=False,
        enabled_tools=("calculate_metric",),
        tool_error_policy="continue",
    )
    model = FakeModel([
        make_ai_message("", invalid_tool_calls=[invalid_call()]),
        make_ai_message("Recovered."),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.stop_reason == "final_answer"
    assert trace.final_answer == "Recovered."
    assert any(step.kind == "error" for step in trace.steps)
    assert sum(1 for message in trace.messages if message["type"] == "tool") == 1


def test_invalid_tool_call_policy_stop():
    config = make_config(
        rag_enabled=False,
        enabled_tools=("calculate_metric",),
        tool_error_policy="stop",
    )
    model = FakeModel([
        make_ai_message("", invalid_tool_calls=[invalid_call()]),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.stop_reason == "tool_error"
    assert trace.final_answer is None
    assert trace.steps[-2].kind == "error"
    assert "malformed" in (trace.steps[-2].error or "").lower()


def test_mixed_valid_and_invalid_tool_calls_append_both_observations():
    config = make_config(
        rag_enabled=False,
        enabled_tools=("calculate_metric",),
        tool_error_policy="continue",
    )
    model = FakeModel([
        make_ai_message(
            "",
            tool_calls=[tool_call()],
            invalid_tool_calls=[invalid_call()],
        ),
        make_ai_message("Done."),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert [step.kind for step in trace.steps] == ["model", "tool", "error", "model", "stop"]
    assert sum(1 for message in trace.messages if message["type"] == "tool") == 2


def test_tool_validation_error_policy_continue():
    config = make_config(
        rag_enabled=False,
        enabled_tools=("calculate_metric",),
        tool_error_policy="continue",
    )
    model = FakeModel([
        make_ai_message("", tool_calls=[tool_call(args={})]),
        make_ai_message("Recovered."),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.stop_reason == "final_answer"
    assert any(step.kind == "error" for step in trace.steps)


def test_tool_validation_error_policy_stop():
    config = make_config(
        rag_enabled=False,
        enabled_tools=("calculate_metric",),
        tool_error_policy="stop",
    )
    model = FakeModel([
        make_ai_message("", tool_calls=[tool_call(args={})]),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.stop_reason == "tool_error"
    assert trace.final_answer is None


def test_refusal_response_records_model_error():
    config = make_config(rag_enabled=False, enabled_tools=())
    model = FakeModel([
        make_ai_message([{"type": "refusal", "refusal": "I cannot help with that."}]),
    ])
    trace = run_harness(make_snapshot(config=config), model)
    assert trace.stop_reason == "model_error"
    assert trace.final_answer is None
    assert any(
        step.kind == "error" and "cannot help" in (step.error or "").lower()
        for step in trace.steps
    )


def test_empty_model_response_records_model_error():
    config = make_config(rag_enabled=False, enabled_tools=())
    trace = run_harness(make_snapshot(config=config), FakeModel([make_ai_message([])]))
    assert trace.stop_reason == "model_error"
    assert trace.final_answer is None
    assert any(step.kind == "error" for step in trace.steps)
