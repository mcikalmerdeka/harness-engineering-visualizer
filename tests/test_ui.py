from harnessviz.ui import (
    config_diff_rows,
    format_duration,
    format_ms,
    format_tokens,
    stop_reason_icon,
    stop_reason_label,
)
from tests.conftest import make_config


def test_format_tokens():
    assert format_tokens(0) == "0"
    assert format_tokens(1234) == "1,234"


def test_format_ms():
    assert format_ms(None) == "—"
    assert format_ms(12.3) == "12 ms"
    assert format_ms(1234) == "1.2 s"


def test_format_duration():
    assert format_duration(0.5) == "0.5 s"
    assert format_duration(65) == "1m 5s"


def test_stop_reason_labels_and_icons():
    assert stop_reason_label("final_answer") == "Final answer"
    assert stop_reason_label("max_steps") == "Max steps reached"
    assert stop_reason_label("timeout") == "Timed out"
    assert stop_reason_label("tool_error") == "Tool error"
    assert stop_reason_label("model_error") == "Model error"
    assert stop_reason_icon("final_answer") == ":material/check_circle:"
    assert stop_reason_icon("model_error") == ":material/error:"


def test_config_diff_rows_compare_raw_long_prompts():
    base = make_config(system_prompt="x" * 200)
    changed = make_config(system_prompt="x" * 190 + "changed")
    rows = config_diff_rows(base, changed)
    row = next(item for item in rows if item["Setting"] == "System Prompt")
    assert row["Changed"] is True
