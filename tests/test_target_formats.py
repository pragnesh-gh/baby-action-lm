import pytest

from babyactionlm.schema import ToolCall
from babyactionlm.target_formats import target_format


def call(name, **arguments):
    return ToolCall(name=name, arguments=arguments)


EVENT = call("create_calendar_event", datetime="2025-05-23T10:00:00", title="Team sync")
EMAIL = call("send_email", body="See you", subject="Hi", to="a@b.com")
JSON = target_format("json_v2")
FUNC = target_format("func_v1")


def test_json_v2_single_call_is_a_list_in_canonical_key_order():
    assert JSON.render([EVENT]) == (
        '[{"name":"create_calendar_event","arguments":'
        '{"title":"Team sync","datetime":"2025-05-23T10:00:00"}}]'
    )


def test_func_single_call_uses_canonical_order_and_quoted_values():
    assert FUNC.render([EVENT]) == 'create_calendar_event(title="Team sync", datetime="2025-05-23T10:00:00")'


def test_multi_call_row_renders_every_call_in_order():
    assert JSON.render([EMAIL, call("turn_on_flashlight")]) == (
        '[{"name":"send_email","arguments":{"to":"a@b.com","subject":"Hi","body":"See you"}},'
        '{"name":"turn_on_flashlight","arguments":{}}]'
    )
    assert FUNC.render([EMAIL, call("turn_on_flashlight")]) == (
        'send_email(to="a@b.com", subject="Hi", body="See you")\nturn_on_flashlight()'
    )


def test_no_argument_tool_is_written_with_empty_brackets():
    assert FUNC.render([call("open_wifi_settings")]) == "open_wifi_settings()"


def test_null_arguments_are_dropped():
    contact = call("create_contact", first_name="Asha", last_name="Rao", phone_number=None, email="a@r.in")
    assert FUNC.render([contact]) == 'create_contact(first_name="Asha", last_name="Rao", email="a@r.in")'
    assert '"phone_number"' not in JSON.render([contact])


def test_special_characters_are_escaped_json_style_and_non_ascii_kept():
    value = 'say "hi"; path C:\\x\nnext line café'
    rendered = FUNC.render([call("show_map", query=value)])
    assert rendered == 'show_map(query="say \\"hi\\"; path C:\\\\x\\nnext line café")'
    assert "\n" not in rendered
    assert JSON.render([call("show_map", query=value)]) == (
        '[{"name":"show_map","arguments":{"query":"say \\"hi\\"; path C:\\\\x\\nnext line café"}}]'
    )


def test_unknown_tool_or_key_raises():
    with pytest.raises(ValueError):
        FUNC.render([call("make_coffee")])
    with pytest.raises(ValueError):
        JSON.render([call("show_map", query="x", zoom="3")])


def test_parse_json_v2_reads_every_call():
    text = JSON.render([EMAIL, call("turn_on_flashlight")])
    assert JSON.parse(text) == [
        call("send_email", to="a@b.com", subject="Hi", body="See you"),
        call("turn_on_flashlight"),
    ]


def test_parse_json_v2_recovers_complete_calls_from_truncated_output():
    text = '[{"name":"send_email","arguments":{"to":"a@b.com"}},{"name":"show_map","arguments":{"query":"Asha'
    assert JSON.parse(text) == [call("send_email", to="a@b.com")]


def test_parse_json_v2_gives_one_parse_error_when_nothing_is_recoverable():
    for text in ['[{"name":"show_map","arguments":{"query":"Asha', "I cannot help", '{"arguments":{}}']:
        (result,) = JSON.parse(text)
        assert result.name is None and result.parse_error and result.raw == text


def test_parse_func_reads_every_line():
    text = FUNC.render([EMAIL, call("turn_on_flashlight")])
    assert FUNC.parse(text) == [
        call("send_email", to="a@b.com", subject="Hi", body="See you"),
        call("turn_on_flashlight"),
    ]


def test_parse_func_keeps_earlier_calls_when_last_line_is_truncated():
    text = 'send_email(to="a@b.com")\nshow_map(query="Asha'
    first, second = FUNC.parse(text)
    assert first == call("send_email", to="a@b.com")
    assert second.name is None and second.parse_error and second.raw == 'show_map(query="Asha'


def test_parse_func_turns_junk_lines_into_errors_and_ignores_blank_lines():
    text = 'tings.show_map(query="x")\n\nshow_map("x")\nshow_map(query=3)\nshow_map(query="ok")\n'
    results = FUNC.parse(text)
    assert [result.parsed for result in results] == [False, False, False, True]
    assert results[-1] == call("show_map", query="ok")


def test_parse_func_splits_on_newline_only_not_other_line_breaks():
    value = "a\u2028b\x85c"
    assert FUNC.parse(FUNC.render([call("show_map", query=value)])) == [call("show_map", query=value)]


def test_parse_func_on_empty_output_gives_one_parse_error():
    (result,) = FUNC.parse("   ")
    assert result.name is None and result.parse_error


@pytest.mark.parametrize(
    ("fmt", "text", "output_format"),
    [("json_v2", '[{"name":"open_wifi_settings","arguments":{}}]', "json"), ("func_v1", "open_wifi_settings()", "function")],
)
def test_format_ids_select_renderer_parser_and_metrics_format(fmt, text, output_format):
    selected = target_format(fmt)
    assert selected.render([call("open_wifi_settings")]) == text
    assert selected.parse(text) == [call("open_wifi_settings")]
    assert selected.metrics_format == output_format


def test_unknown_format_id_raises():
    with pytest.raises(ValueError):
        target_format("json_v1")


def test_parse_func_rejects_repeated_keywords():
    (result,) = FUNC.parse('show_map(query="a", query="b")')
    assert result.name is None and result.parse_error


def test_both_formats_accept_string_values_only():
    with pytest.raises(ValueError):
        FUNC.render([call("show_map", query=5)])
    with pytest.raises(ValueError):
        JSON.render([call("show_map", query=5)])
    (result,) = JSON.parse('[{"name":"show_map","arguments":{"query":3}}]')
    assert result.name is None and result.parse_error
    (result,) = FUNC.parse("show_map(query=3)")
    assert result.name is None and result.parse_error
