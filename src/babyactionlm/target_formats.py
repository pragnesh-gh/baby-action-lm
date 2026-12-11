"""v2 target formats: a JSON list of calls and function-style calls.

Ticket 05. Both formats render a row's gold calls in the argument order
of ``CANONICAL_ARGUMENTS`` and parse model output back into ``list[ToolCall]``. The ``Tools:``
signatures use the same order. Parsers never raise: output they cannot read becomes a
``ToolCall`` with ``parse_error`` set.

Get a format with ``target_format(name)`` and use its ``.render(calls)`` and ``.parse(text)``.
``TARGET_FORMATS`` lists the v2 format ids. The v1 formats ``json_v1`` and ``dsl_v1`` are in
``formatting``.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from babyactionlm.metrics_v2 import OutputFormat
from babyactionlm.schema import ToolCall, clean_arguments

CANONICAL_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "turn_on_flashlight": (),
    "turn_off_flashlight": (),
    "open_wifi_settings": (),
    "show_map": ("query",),
    "send_email": ("to", "subject", "body"),
    "create_contact": ("first_name", "last_name", "phone_number", "email"),
    "create_calendar_event": ("title", "datetime"),
}


def _canonical_arguments(call: ToolCall) -> dict[str, str]:
    """Return a call's non-null arguments in canonical order.

    Raises ValueError on an unknown tool or key, or on a non-string value. All values are
    strings; datetimes arrive as ISO strings from ``clean_arguments``.
    """
    if call.name not in CANONICAL_ARGUMENTS:
        raise ValueError(f"unknown tool: {call.name!r}")
    order = CANONICAL_ARGUMENTS[call.name]
    unknown = set(call.arguments) - set(order)
    if unknown:
        raise ValueError(f"unknown argument(s) for {call.name}: {sorted(unknown)}")
    arguments = {key: call.arguments[key] for key in order if call.arguments.get(key) is not None}
    non_strings = sorted(key for key, value in arguments.items() if not isinstance(value, str))
    if non_strings:
        raise ValueError(f"non-string argument(s) for {call.name}: {non_strings}")
    return arguments


def _render_json_v2(calls: Sequence[ToolCall]) -> str:
    """Render calls as a compact JSON list: ``[{"name":…,"arguments":{…}}, …]``."""
    payload = [{"name": call.name, "arguments": _canonical_arguments(call)} for call in calls]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _render_one_func(call: ToolCall) -> str:
    """Render one call as ``name(k="v", …)``; values are JSON strings, so quotes and newlines are escaped."""
    arguments = ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in _canonical_arguments(call).items()
    )
    return f"{call.name}({arguments})"


def _render_func(calls: Sequence[ToolCall]) -> str:
    """Render calls function-style, one ``name(k="v", …)`` per line."""
    return "\n".join(_render_one_func(call) for call in calls)


def _parse_error_call(text: str, reason: str) -> ToolCall:
    """Return the ToolCall that stands for output the parser could not read."""
    return ToolCall(name=None, arguments={}, raw=text, parse_error=reason)


def _call_from_object(obj: Any) -> ToolCall | None:
    """Turn one decoded ``{"name":…,"arguments":{…}}`` object into a ToolCall, or None if it is not one.

    A non-string argument value gives None, so JSON is as strict as function-style.
    """
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
        return None
    arguments = obj.get("arguments", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return None
    cleaned = clean_arguments(arguments)
    if not all(isinstance(value, str) for value in cleaned.values()):
        return None
    return ToolCall(name=obj["name"], arguments=cleaned)


def _recover_objects(text: str) -> list[ToolCall]:
    """Decode every complete call object in text, scanning left to right."""
    decoder = json.JSONDecoder()
    calls: list[ToolCall] = []
    position = text.find("{")
    while position >= 0:
        try:
            obj, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            position = text.find("{", position + 1)
            continue
        found = _call_from_object(obj)
        if found is None:
            position = text.find("{", position + 1)
            continue
        calls.append(found)
        position = text.find("{", end)
    return calls


def _parse_json_v2(text: str) -> list[ToolCall]:
    """Parse JSON v2 output into calls.

    It tries ``json.loads`` on the whole output first. If that fails or does not give a list of
    calls, it recovers every complete call object. If it recovers nothing, it returns a single
    parse-error call.
    """
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        loaded = None
    if isinstance(loaded, list):
        calls = [_call_from_object(item) for item in loaded]
        if all(found is not None for found in calls):
            return [found for found in calls if found is not None]
    recovered = _recover_objects(text)
    return recovered or [_parse_error_call(text, "no complete JSON tool call found")]


def _parse_func_line(line: str) -> ToolCall:
    """Parse one ``name(k="v", …)`` line strictly with ``ast``."""
    try:
        node = ast.parse(line.strip(), mode="eval").body
    except SyntaxError as exc:
        return _parse_error_call(line, f"not a valid call: {exc.msg}")
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return _parse_error_call(line, "not a call to a bare tool name")
    if node.args:
        return _parse_error_call(line, "positional arguments are not allowed")
    arguments: dict[str, Any] = {}
    for keyword in node.keywords:
        value = keyword.value
        if keyword.arg is None or not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            return _parse_error_call(line, "arguments must be keyword=string")
        if keyword.arg in arguments:
            return _parse_error_call(line, f"repeated argument {keyword.arg!r}")
        arguments[keyword.arg] = value.value
    return ToolCall(name=node.func.id, arguments=arguments)


def _parse_func(text: str) -> list[ToolCall]:
    """Parse function-style output line by line.

    Lines are split on ``\n`` only (values may hold other line-break characters). Blank lines
    are skipped; a bad line becomes a parse-error call while the other lines still count.
    Output with no non-blank line gives a single parse-error call.
    """
    calls = [_parse_func_line(line) for line in text.split("\n") if line.strip()]
    return calls or [_parse_error_call(text, "empty output")]


@dataclass(frozen=True)
class TargetFormat:
    """One v2 target format: its renderer, its parser and its ``metrics_v2`` output format."""

    render: Callable[[Sequence[ToolCall]], str]
    parse: Callable[[str], list[ToolCall]]
    metrics_format: OutputFormat


TARGET_FORMATS: dict[str, TargetFormat] = {
    "json_v2": TargetFormat(_render_json_v2, _parse_json_v2, "json"),
    "func_v1": TargetFormat(_render_func, _parse_func, "function"),
}


def target_format(fmt: str) -> TargetFormat:
    """Return v2 format ``fmt`` (``json_v2`` or ``func_v1``); raise on any other id."""
    if fmt not in TARGET_FORMATS:
        raise ValueError(f"unknown v2 target format: {fmt!r} (expected one of {sorted(TARGET_FORMATS)})")
    return TARGET_FORMATS[fmt]
