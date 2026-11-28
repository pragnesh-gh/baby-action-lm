"""Turn dataset records into prompts and target strings for the model.

``COMMAND_HEADER`` comes before the user's command in every prompt. ``evaluate.py`` looks for it
to find out if the trim of the prompt cut into the command. ``OUTPUT_CUE`` ends every v2 prompt
and is the same for each target format, so the v2 prompts are byte-identical.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from babyactionlm.data import MobileActionRecord, gold_calls, parse_date_line
from babyactionlm.schema import from_dataset_function
from babyactionlm.target_formats import CANONICAL_ARGUMENTS, TARGET_FORMATS
from babyactionlm.target_formats import target_format as get_target_format

COMMAND_HEADER = "Command:"


@dataclass(frozen=True)
class FormattedExample:
    """A prompt and its target text, ready for training or evaluation."""
    id: str
    split: str
    prompt: str
    target: str


def tool_signature(tool: dict[str, Any]) -> str:
    """Return a short signature like name(arg1,arg2) for a tool."""
    function = tool["function"]
    parameters = function.get("parameters") or {}
    properties = parameters.get("properties") or {}
    argument_names = [name for name, spec in properties.items() if spec is not None]
    return f"{function['name']}({','.join(argument_names)})"


def extract_user_command(record: MobileActionRecord) -> str:
    """Return the user's command text from a record."""
    return str(record.messages[1]["content"])


def extract_gold_function(record: MobileActionRecord) -> dict[str, Any]:
    """Return the correct function call stored in a record."""
    return dict(record.messages[2]["tool_calls"][0]["function"])


def format_dsl_target(record: MobileActionRecord) -> str:
    """Write the gold tool call in the compact tool=...;key=value format."""
    tool_call = from_dataset_function(extract_gold_function(record))
    parts = [f"tool={quote(str(tool_call.name), safe='')}"]
    for key, value in tool_call.arguments.items():
        parts.append(f"{quote(str(key), safe='')}={quote(str(value), safe='')}")
    return ";".join(parts)


def format_json_target(record: MobileActionRecord) -> str:
    """Write the gold tool call as compact JSON."""
    tool_call = from_dataset_function(extract_gold_function(record))
    return json.dumps(
        {"name": tool_call.name, "arguments": tool_call.arguments},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def format_target(record: MobileActionRecord, target_format: str = "json_v1") -> str:
    """Write the gold call(s) in the chosen target format.

    The v2 formats (``json_v2``, ``func_v1``) write every gold call. The v1 formats write only
    the first; they exist to measure the v1 models again.
    """
    if target_format in TARGET_FORMATS:
        return get_target_format(target_format).render(gold_calls(record))
    if target_format == "json_v1":
        return format_json_target(record)
    if target_format == "dsl_v1":
        return format_dsl_target(record)
    raise ValueError(f"unknown target format: {target_format}")


def format_prompt(record: MobileActionRecord, target_format: str = "json_v1") -> str:
    """Build the v1 prompt: task line, tool list, command, then the output label (JSON: or TOOL:)."""
    tools = "; ".join(tool_signature(tool) for tool in record.tools)
    output_label = "TOOL:" if target_format == "dsl_v1" else "JSON:"
    return "\n".join(
        [
            "Task: map the command to one mobile tool call.",
            f"Tools: {tools}",
            f"{COMMAND_HEADER} {extract_user_command(record)}",
            output_label,
        ]
    )


def canonical_signature(tool: str) -> str:
    """Return a tool's signature in canonical argument order, e.g. ``send_email(to, subject, body)``."""
    return f"{tool}({', '.join(CANONICAL_ARGUMENTS[tool])})"


OUTPUT_CUE = "Output:"


def render_prompt(record: MobileActionRecord, include_tool_list: bool = False) -> str:
    """Build the v2 prompt: date line, optional tool list, command, output cue.

    The date comes from the row's own developer message, never today's date. The tool
    list is for the ablation only; it lists every tool in canonical order. The prompt ends
    with a newline after the cue, so the target starts on its own line.
    """
    lines = [parse_date_line(str(record.messages[0]["content"]))]
    if include_tool_list:
        lines.append("Tools: " + "; ".join(canonical_signature(tool) for tool in CANONICAL_ARGUMENTS))
    lines.append(f"{COMMAND_HEADER} {extract_user_command(record)}")
    lines.append(OUTPUT_CUE)
    return "\n".join(lines) + "\n"


def format_example(
    record: MobileActionRecord, target_format: str = "json_v1", include_tool_list: bool = False
) -> FormattedExample:
    """Build the prompt and target for one record.

    The v2 formats get the v2 prompt (``render_prompt``, the same prompt for each v2 format).
    ``include_tool_list`` applies to them only. The v1 formats get the v1 prompt (``format_prompt``).
    """
    if target_format in TARGET_FORMATS:
        prompt = render_prompt(record, include_tool_list=include_tool_list)
    else:
        prompt = format_prompt(record, target_format=target_format)
    return FormattedExample(
        id=record.id,
        split=record.split,
        prompt=prompt,
        target=format_target(record, target_format=target_format),
    )
