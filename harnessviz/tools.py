"""Agent tools and their model-facing JSON schemas."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool, tool


@tool
def calculate_metric(metric_name: str, values: str) -> str:
    """
    Compute an official business metric using the centralized metrics logic.

    This tool represents the company's authoritative metrics service.
    Product and strategy documents intentionally omit calculation formulas
    and defer all computations to this tool to ensure consistency.

    IMPORTANT:
    - The input values are assumed to be pre-aggregated outputs from data pipelines
      (e.g., totals, counts, retained revenue).
    - This tool should be used whenever a document explicitly references
      the "metrics service" or "official calculation".

    Args:
        metric_name: Name of the metric to compute.
            Supported values:
            - "nrr": Net Revenue Retention
            - "stam": Successful Transactions per Active Merchant
            - "payment_success_rate": Adjusted Payment Success Rate

        values: Comma-separated numeric values required for the metric.
            The expected inputs depend on the metric:
            - nrr: retained_revenue, starting_revenue
            - stam: successful_transactions, active_merchants
            - payment_success_rate: successful_payments, valid_payment_attempts

    Returns:
        A human-readable string containing the official computed metric.
    """
    try:
        nums = [float(value.strip()) for value in values.split(",")]
        metric = metric_name.lower()

        if metric == "nrr":
            if len(nums) >= 2 and nums[1] != 0:
                result = (nums[0] / nums[1]) * 100
                return f"Net Revenue Retention (NRR): {result:.2f}%"

        elif metric == "stam":
            if len(nums) >= 2 and nums[1] != 0:
                result = nums[0] / nums[1]
                return f"STAM: {result:.2f} successful transactions per merchant"

        elif metric == "payment_success_rate":
            if len(nums) >= 2 and nums[1] != 0:
                result = (nums[0] / nums[1]) * 100
                return f"Payment Success Rate (Adjusted): {result:.2f}%"

        return (
            f"Metric '{metric_name}' could not be computed. "
            "Please verify the metric name and input values."
        )

    except Exception as exc:  # noqa: BLE001 - tool errors are observations, not crashes
        return f"Error computing metric '{metric_name}': {exc}"


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


TOOLS: dict[str, BaseTool] = {
    "calculate_metric": calculate_metric,
    "get_current_time": get_current_time,
}
DEFAULT_ENABLED_TOOLS: tuple[str, ...] = tuple(TOOLS)


def tool_schema(tool: BaseTool) -> dict[str, Any]:
    """Return the exact JSON schema bound to the model for one tool."""
    schema = getattr(tool, "tool_call_schema", None) or getattr(tool, "args_schema", None)
    if schema is None:
        return {}
    if isinstance(schema, dict):
        return schema
    model_json_schema = getattr(schema, "model_json_schema", None)
    if callable(model_json_schema):
        return model_json_schema()
    return {}


def tool_schemas(enabled: Sequence[str]) -> list[dict[str, Any]]:
    """Return schemas for the enabled tools, preserving registry order."""
    return [tool_schema(TOOLS[name]) for name in enabled if name in TOOLS]
