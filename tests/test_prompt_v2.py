"""Tests for the v2 prompt (ticket 04, G04-4/G04-5)."""

import pytest

from babyactionlm.data import MobileActionRecord
from babyactionlm.formatting import render_prompt

DEVELOPER = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2025-06-04T15:29:23\n"
    "Day of week is Wednesday\n"
    "You are a model that can do function calling with the following functions\n"
)


def _record(command="Turn on the flashlight", developer=DEVELOPER):
    return MobileActionRecord(
        id="mobile-actions-000001",
        split="train",
        tools=[],
        messages=[
            {"role": "developer", "content": developer},
            {"role": "user", "content": command},
            {"role": "assistant", "tool_calls": [{"function": {"name": "turn_on_flashlight", "arguments": {}}}]},
        ],
    )


def test_render_prompt_default_has_date_command_and_cue_only():
    assert render_prompt(_record()) == (
        "Date: 2025-06-04 (Wednesday) 15:29\n"
        "Command: Turn on the flashlight\n"
        "Output:\n"
    )


def test_render_prompt_with_tool_list_puts_canonical_signatures_after_the_date():
    assert render_prompt(_record(), include_tool_list=True) == (
        "Date: 2025-06-04 (Wednesday) 15:29\n"
        "Tools: turn_on_flashlight(); turn_off_flashlight(); open_wifi_settings(); show_map(query); "
        "send_email(to, subject, body); create_contact(first_name, last_name, phone_number, email); "
        "create_calendar_event(title, datetime)\n"
        "Command: Turn on the flashlight\n"
        "Output:\n"
    )


def test_render_prompt_keeps_command_text_verbatim():
    command = 'Email "Bob" at bob+1@x.org\nsubject: Hi; thanks'
    assert f"Command: {command}\nOutput:\n" in render_prompt(_record(command=command))


def test_render_prompt_raises_when_the_date_is_missing():
    with pytest.raises(ValueError):
        render_prompt(_record(developer="Current date: 2026-04-28"))
