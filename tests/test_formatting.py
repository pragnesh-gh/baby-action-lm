from datetime import datetime

from babyactionlm.data import MobileActionRecord
from babyactionlm.formatting import format_example, format_target, tool_signature


def _record():
    return MobileActionRecord(
        id="mobile-actions-000001",
        split="train",
        tools=[
            {
                "function": {
                    "name": "create_calendar_event",
                    "parameters": {
                        "properties": {"title": {"type": "STRING"}, "datetime": {"type": "STRING"}, "body": None},
                        "required": ["title", "datetime"],
                    },
                }
            }
        ],
        messages=[
            {"role": "developer", "content": "Current date: 2026-04-28"},
            {"role": "user", "content": "Schedule project review tomorrow at 10:30."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "create_calendar_event",
                            "arguments": {
                                "title": "Project Review",
                                "datetime": datetime(2026, 4, 29, 10, 30),
                                "body": None,
                            },
                        }
                    }
                ],
            },
        ],
    )


def test_tool_signature_uses_only_available_non_null_parameters():
    assert tool_signature(_record().tools[0]) == "create_calendar_event(title,datetime)"


def test_format_target_outputs_compact_canonical_json():
    assert format_target(_record()) == (
        '{"name":"create_calendar_event","arguments":'
        '{"title":"Project Review","datetime":"2026-04-29T10:30:00"}}'
    )


def test_format_example_uses_compact_prompt_and_target():
    example = format_example(_record())

    assert "Tools: create_calendar_event(title,datetime)" in example.prompt
    assert "Command: Schedule project review tomorrow at 10:30." in example.prompt
    assert example.prompt.endswith("JSON:")
    assert example.target.startswith('{"name":"create_calendar_event"')


def test_format_target_can_emit_parse_friendly_dsl():
    target = format_target(_record(), target_format="dsl_v1")

    assert target == "tool=create_calendar_event;title=Project%20Review;datetime=2026-04-29T10%3A30%3A00"


def test_format_example_labels_dsl_output_prompt():
    example = format_example(_record(), target_format="dsl_v1")

    assert example.prompt.endswith("TOOL:")
    assert example.target.startswith("tool=create_calendar_event")


DEVELOPER_V2 = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2025-06-04T15:29:41\n"
    "Day of week is Wednesday"
)


def _multi_call_record():
    return MobileActionRecord(
        id="mobile-actions-000002",
        split="train",
        tools=[],
        messages=[
            {"role": "developer", "content": DEVELOPER_V2},
            {"role": "user", "content": "Email Bo and turn on the flashlight."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "send_email", "arguments": {"body": "Hi", "subject": "Hey", "to": "bo@x.io"}}},
                    {"function": {"name": "turn_on_flashlight", "arguments": {}}},
                ],
            },
        ],
    )


def test_format_target_v2_formats_render_every_gold_call():
    record = _multi_call_record()
    assert format_target(record, target_format="json_v2") == (
        '[{"name":"send_email","arguments":{"to":"bo@x.io","subject":"Hey","body":"Hi"}},'
        '{"name":"turn_on_flashlight","arguments":{}}]'
    )
    assert format_target(record, target_format="func_v1") == (
        'send_email(to="bo@x.io", subject="Hey", body="Hi")\nturn_on_flashlight()'
    )


def test_format_example_v2_formats_share_the_v2_prompt():
    record = _multi_call_record()
    expected = "Date: 2025-06-04 (Wednesday) 15:29\nCommand: Email Bo and turn on the flashlight.\nOutput:\n"
    assert format_example(record, target_format="json_v2").prompt == expected
    assert format_example(record, target_format="func_v1").prompt == expected
    with_tools = format_example(record, target_format="func_v1", include_tool_list=True).prompt
    assert with_tools.startswith("Date: 2025-06-04 (Wednesday) 15:29\nTools: turn_on_flashlight()")
