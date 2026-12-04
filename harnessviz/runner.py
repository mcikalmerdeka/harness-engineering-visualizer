"""Explicit harness loop with first-class trace emission."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import ToolMessage, convert_to_messages
from langchain_core.tools import BaseTool

from .tools import TOOLS
from .trace import (
    ContextSnapshot,
    RunTrace,
    TokenUsage,
    ToolCall,
    TraceStep,
    add_usage,
    message_text,
    message_to_trace_dict,
    new_run_id,
    usage_from_response,
)

_STOP_TITLES = {
    "final_answer": "Final answer",
    "max_steps": "Max steps reached",
    "timeout": "Timed out",
    "tool_error": "Tool error",
    "model_error": "Model error",
}


def _is_timeout(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    try:
        from openai import APITimeoutError

        if isinstance(exc, APITimeoutError):
            return True
    except ImportError:
        pass
    name = type(exc).__name__.lower()
    return "timeout" in name or "timed out" in str(exc).lower()


def _stringify_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    if result is None:
        return ""
    try:
        return json.dumps(result, default=str)
    except (TypeError, ValueError):
        return str(result)


def _refusal_text(response: Any) -> str:
    """Extract refusal blocks from a Responses API message."""
    content = getattr(response, "content", None)
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "refusal":
            refusal = block.get("refusal")
            if refusal:
                parts.append(str(refusal))
    return "\n".join(parts)


def _stop_detail(stop_reason: str, config: Any) -> str:
    if stop_reason == "final_answer":
        return "The model returned a final answer."
    if stop_reason == "max_steps":
        return f"Reached the {config.max_steps} model-call limit."
    if stop_reason == "timeout":
        return f"Exceeded the {config.timeout_seconds:g}s timeout."
    if stop_reason == "tool_error":
        return "A tool failed and the configured policy stopped the run."
    return "The model call failed."


def run_harness(
    snapshot: ContextSnapshot,
    model: Any,
    on_step: Callable[[TraceStep], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    tool_registry: Mapping[str, BaseTool] = TOOLS,
) -> RunTrace:
    """Execute one run and return an immutable, complete or partial trace."""
    config = snapshot.config
    messages = convert_to_messages(list(snapshot.messages))
    steps: list[TraceStep] = []
    usage = TokenUsage(0, 0, 0)
    started_at = datetime.now(timezone.utc)
    started = clock()
    stop_reason = "max_steps"
    final_answer: str | None = None
    error_text: str | None = None

    def append_step(step: TraceStep) -> None:
        steps.append(step)
        if on_step is not None:
            on_step(step)

    def stop_now(reason: str, error: str | None = None) -> None:
        nonlocal stop_reason, error_text
        stop_reason = reason
        error_text = error

    for model_call in range(1, config.max_steps + 1):
        if clock() - started > config.timeout_seconds:
            message = (
                f"Run exceeded the {config.timeout_seconds:g}s timeout "
                f"before model call {model_call}."
            )
            append_step(
                TraceStep(
                    index=len(steps) + 1,
                    kind="error",
                    title="Timeout",
                    detail=message,
                    error=message,
                )
            )
            stop_now("timeout", message)
            break

        request_messages = list(messages)
        model_started = time.monotonic()
        try:
            response = model.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - failures become trace steps
            latency_ms = int((time.monotonic() - model_started) * 1000)
            error = str(exc) or type(exc).__name__
            timed_out = _is_timeout(exc)
            append_step(
                TraceStep(
                    index=len(steps) + 1,
                    kind="error",
                    title="Model call timed out" if timed_out else "Model call failed",
                    detail=error,
                    latency_ms=latency_ms,
                    error=error,
                )
            )
            stop_now("timeout" if timed_out else "model_error", error)
            break

        latency_ms = int((time.monotonic() - model_started) * 1000)
        text = message_text(response)
        step_usage = usage_from_response(response, request_messages, text)
        usage = add_usage(usage, step_usage)
        messages.append(response)

        valid_calls = list(getattr(response, "tool_calls", []) or [])
        invalid_calls = list(getattr(response, "invalid_tool_calls", []) or [])
        requested_tools = bool(valid_calls or invalid_calls)

        if requested_tools:
            model_title = "Model requested tools"
        elif text.strip():
            model_title = "Final answer"
        else:
            model_title = "Model response"

        append_step(
            TraceStep(
                index=len(steps) + 1,
                kind="model",
                title=model_title,
                detail=text or None,
                usage=step_usage,
                latency_ms=latency_ms,
                raw=message_to_trace_dict(response),
            )
        )

        if not requested_tools:
            refusal = _refusal_text(response)
            if not text.strip():
                error = refusal or "The model returned an empty response."
                append_step(
                    TraceStep(
                        index=len(steps) + 1,
                        kind="error",
                        title="Model refusal" if refusal else "Empty model response",
                        detail=error,
                        error=error,
                    )
                )
                stop_now("model_error", error)
                break
            final_answer = text
            stop_now("final_answer")
            break

        def append_tool_failure(
            title: str,
            call_id: str,
            name: str,
            arguments: dict[str, Any],
            error: str,
            latency_ms: int | None = None,
        ) -> None:
            append_step(
                TraceStep(
                    index=len(steps) + 1,
                    kind="error",
                    title=title,
                    detail=error,
                    tool_call=ToolCall(
                        id=call_id,
                        name=name,
                        arguments=arguments,
                        error=error,
                        latency_ms=latency_ms,
                    ),
                    latency_ms=latency_ms,
                    error=error,
                )
            )
            if call_id:
                messages.append(
                    ToolMessage(content=f"Error: {error}", tool_call_id=call_id)
                )

        stop_after_tools = False
        for call in valid_calls:
            name = str(call.get("name", ""))
            call_id = str(call.get("id", ""))
            arguments = call.get("args") or {}
            if not isinstance(arguments, dict):
                arguments = {"value": arguments}

            if name not in config.enabled_tools:
                error = f"Tool '{name}' is disabled by policy."
                append_tool_failure(
                    f"Tool disabled: {name}", call_id, name, arguments, error
                )
                if config.tool_error_policy == "stop" or not call_id:
                    stop_now("tool_error", error)
                    stop_after_tools = True
                    break
                continue

            selected_tool = tool_registry.get(name)
            if selected_tool is None:
                error = f"Tool '{name}' is not available."
                append_tool_failure(
                    f"Tool unavailable: {name}", call_id, name, arguments, error
                )
                if config.tool_error_policy == "stop" or not call_id:
                    stop_now("tool_error", error)
                    stop_after_tools = True
                    break
                continue

            tool_started = time.monotonic()
            try:
                result = _stringify_result(selected_tool.invoke(arguments))
            except Exception as exc:  # noqa: BLE001 - tool errors are observations
                tool_latency_ms = int((time.monotonic() - tool_started) * 1000)
                error = str(exc) or type(exc).__name__
                append_tool_failure(
                    f"Tool error: {name}",
                    call_id,
                    name,
                    arguments,
                    error,
                    tool_latency_ms,
                )
                if config.tool_error_policy == "stop" or not call_id:
                    stop_now("tool_error", error)
                    stop_after_tools = True
                    break
                continue

            tool_latency_ms = int((time.monotonic() - tool_started) * 1000)
            append_step(
                TraceStep(
                    index=len(steps) + 1,
                    kind="tool",
                    title=name,
                    detail=result,
                    tool_call=ToolCall(
                        id=call_id,
                        name=name,
                        arguments=arguments,
                        result=result,
                        latency_ms=tool_latency_ms,
                    ),
                    latency_ms=tool_latency_ms,
                )
            )
            messages.append(ToolMessage(content=result, tool_call_id=call_id))

        if not stop_after_tools:
            for call in invalid_calls:
                name = str(call.get("name") or "unknown")
                call_id = str(call.get("id") or "")
                raw_args = call.get("args")
                arguments = (
                    raw_args if isinstance(raw_args, dict) else {"raw": raw_args}
                )
                error = str(
                    call.get("error") or "Tool arguments could not be parsed."
                )
                append_tool_failure(
                    f"Tool argument error: {name}",
                    call_id,
                    name,
                    arguments,
                    error,
                )
                if config.tool_error_policy == "stop" or not call_id:
                    stop_now("tool_error", error)
                    stop_after_tools = True
                    break

        if stop_after_tools:
            break

    else:
        stop_now("max_steps")

    ended_at = datetime.now(timezone.utc)
    append_step(
        TraceStep(
            index=len(steps) + 1,
            kind="stop",
            title=_STOP_TITLES[stop_reason],
            detail=_stop_detail(stop_reason, config),
            error=error_text,
        )
    )

    return RunTrace(
        id=new_run_id(),
        query=snapshot.query,
        config=config,
        context=snapshot,
        steps=tuple(steps),
        messages=tuple(message_to_trace_dict(message) for message in messages),
        final_answer=final_answer,
        stop_reason=stop_reason,
        usage=usage,
        started_at=started_at,
        ended_at=ended_at,
        error=error_text if stop_reason in {"tool_error", "model_error", "timeout"} else None,
    )
