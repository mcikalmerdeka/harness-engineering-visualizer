import re

from harnessviz.tools import (
    DEFAULT_ENABLED_TOOLS,
    TOOLS,
    calculate_metric,
    get_current_time,
    tool_schema,
    tool_schemas,
)


def test_stam_calculation():
    result = calculate_metric.invoke(
        {"metric_name": "stam", "values": "125000, 500"}
    )
    assert "250.00" in result


def test_nrr_calculation():
    result = calculate_metric.invoke(
        {"metric_name": "nrr", "values": "2500000, 2000000"}
    )
    assert "125.00%" in result


def test_payment_success_rate_calculation():
    result = calculate_metric.invoke(
        {"metric_name": "payment_success_rate", "values": "48500, 50000"}
    )
    assert "97.00%" in result


def test_invalid_metric_returns_readable_error():
    result = calculate_metric.invoke({"metric_name": "unknown", "values": "1, 2"})
    assert "could not be computed" in result


def test_non_numeric_values_return_readable_error():
    result = calculate_metric.invoke({"metric_name": "stam", "values": "abc"})
    assert "Error computing metric" in result


def test_current_time_format():
    result = get_current_time.invoke({})
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", result)


def test_registry_and_schemas():
    assert set(TOOLS) == {"calculate_metric", "get_current_time"}
    assert DEFAULT_ENABLED_TOOLS == ("calculate_metric", "get_current_time")
    schema = tool_schema(TOOLS["calculate_metric"])
    assert set(schema["properties"]) == {"metric_name", "values"}
    assert len(tool_schemas(DEFAULT_ENABLED_TOOLS)) == 2
    assert tool_schemas(()) == []
