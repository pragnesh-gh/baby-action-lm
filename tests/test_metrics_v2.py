import pytest

from babyactionlm.metrics_v2 import EvalRow, score_rows
from babyactionlm.schema import ToolCall


def first_name(raw, fmt):
    """Return the first tool name that score_rows reads from raw output.

    It is read from the confusion matrix of one single-call row, so an invented name
    comes back as "<invented>" and no name as "<none>".
    """
    row = EvalRow(gold=[ToolCall(name="show_map", arguments={})], pred=[], raw=raw, fmt=fmt)
    (bucket,) = score_rows([row])["confusion"]["show_map"]
    return bucket


def test_json_name_is_read_from_truncated_output_with_leading_junk():
    raw = 'tings.{"name":"show_map","arguments":{"query":"create_calendar_event","datet'
    assert first_name(raw, "json") == "show_map"


def test_json_name_comes_from_name_key_not_from_tool_names_in_arguments():
    raw = '{"arguments":{"query":"create_calendar_event"},"name":"show_map"}'
    assert first_name(raw, "json") == "show_map"


def test_json_list_output_gives_first_call_name():
    raw = '[{"name": "send_email", "arguments": {}}, {"name": "create_contact"'
    assert first_name(raw, "json") == "send_email"


def test_invented_name_in_truncated_output_counts_as_invented():
    raw = '.{"name":"show_mam","arguments":{'
    assert first_name(raw, "json") == "<invented>"
    row = EvalRow(gold=[ToolCall(name="show_map", arguments={})], pred=[], raw=raw, fmt="json")
    assert score_rows([row])["summary"]["invented_tool_rate"] == 1.0


def test_no_name_gives_none():
    assert first_name('ara","arguments":{"treate_calendar_tings"', "json") == "<none>"
    assert first_name("I apologize, but I cannot assist", "json") == "<none>"


def test_dsl_name_needs_a_boundary_before_tool():
    assert first_name(".c;tool=show_map;query=create20mail", "dsl") == "show_map"
    assert first_name("tool=turn_on_flashlight", "dsl") == "turn_on_flashlight"
    assert first_name("mam_tool=tings2_t_map;datet", "dsl") == "<none>"


def test_function_style_name_is_found_after_leading_junk():
    assert first_name('show_map(query="cafe")', "function") == "show_map"
    assert first_name('tings.show_map(query="cafe (downtown)")', "function") == "show_map"
    assert first_name("turn_on_flashlight()", "function") == "turn_on_flashlight"
    assert first_name("no call here", "function") == "<none>"


def call(name, **arguments):
    return ToolCall(name=name, arguments=arguments)


def broken(raw):
    return ToolCall(name=None, arguments={}, raw=raw, parse_error="cut off")


MAP = call("show_map", query="Asha's Cafe")


def test_truncated_output_with_correct_tool_counts_for_tool_accuracy_only():
    raw = '{"name":"show_map","arguments":{"query":"Asha'
    row = EvalRow(gold=[MAP], pred=[broken(raw)], raw=raw, fmt="json")
    summary = score_rows([row])["summary"]
    assert summary["tool_accuracy"] == 1.0
    assert summary["parse_rate"] == 0.0
    assert summary["exact_call"] == 0.0
    assert summary["n_matched_calls"] == 0


def test_invented_tool_name_parses_but_does_not_count_for_parse_rate():
    raw = '{"name":"show_mam","arguments":{"query":"Asha\'s Cafe"}}'
    row = EvalRow(gold=[MAP], pred=[call("show_mam", query="Asha's Cafe")], raw=raw, fmt="json")
    summary = score_rows([row])["summary"]
    assert summary["parse_rate"] == 0.0
    assert summary["tool_accuracy"] == 0.0
    assert summary["invented_tool_rate"] == 1.0


def test_multi_call_tool_accuracy_accepts_any_gold_tool_first():
    gold = [call("send_email", to="a@x.com"), call("create_contact", first_name="Ann")]
    raw = 'create_contact(first_name="Ann")'
    row = EvalRow(gold=gold, pred=[call("create_contact", first_name="Ann")], raw=raw, fmt="function")
    assert score_rows([row])["summary"]["tool_accuracy"] == 1.0


EMAIL = call("send_email", to="a@x.com", subject="Hi", body="See you")
CONTACT = call("create_contact", first_name="Ann", last_name="Lee")


def _row(gold, pred, fmt="function"):
    raw = "\n".join(f"{c.name}()" for c in pred)
    return EvalRow(gold=gold, pred=pred, raw=raw, fmt=fmt)


def test_case_a_two_calls_in_swapped_order_are_exact():
    summary = score_rows([_row([EMAIL, CONTACT], [CONTACT, EMAIL])])["summary"]
    assert summary["exact_call"] == 1.0
    assert summary["call_precision"] == 1.0
    assert summary["call_recall"] == 1.0


def test_case_b_repeated_tool_keeps_the_best_copy_and_misses_the_other_call():
    near_miss = call("send_email", to="b@y.com", subject="Hi", body="See you")
    summary = score_rows([_row([EMAIL, CONTACT], [near_miss, EMAIL])])["summary"]
    assert summary["exact_call"] == 0.0
    assert summary["call_precision"] == 0.5
    assert summary["call_recall"] == 0.5
    assert summary["n_matched_calls"] == 1
    assert summary["arg_exact_match"] == 1.0  # the matched copy is the exact one


def test_case_c_wrong_tool_is_a_false_positive_and_its_arguments_are_not_compared():
    summary = score_rows([_row([MAP], [call("create_contact", first_name="Asha's Cafe")])])["summary"]
    assert summary["call_precision"] == 0.0
    assert summary["call_recall"] == 0.0
    assert summary["n_matched_calls"] == 0


def test_partial_credit_one_of_two_calls_right():
    summary = score_rows([_row([EMAIL, CONTACT], [EMAIL])])["summary"]
    assert summary["exact_call"] == 0.0
    assert summary["call_precision"] == 1.0
    assert summary["call_recall"] == 0.5
    assert round(summary["call_f1"], 2) == 0.67


def test_extra_call_breaks_exact_call():
    summary = score_rows([_row([MAP], [MAP, call("turn_on_flashlight")])])["summary"]
    assert summary["exact_call"] == 0.0
    assert summary["call_recall"] == 1.0


def test_trailing_cut_off_call_breaks_exact_call():
    summary = score_rows([_row([EMAIL, CONTACT], [EMAIL, CONTACT, broken('show_map(query="x')])])["summary"]
    assert summary["exact_call"] == 0.0
    assert summary["call_recall"] == 1.0


def test_per_argument_precision_recall_on_a_matched_call():
    pred = call("send_email", to="b@y.com", subject="Hi", body="See you", cc="z@z.com")
    summary = score_rows([_row([EMAIL], [pred])])["summary"]
    assert summary["arg_precision_micro"] == 0.5  # 2 of 4 predicted arguments right
    assert round(summary["arg_recall_micro"], 4) == round(2 / 3, 4)  # 2 of 3 gold arguments
    assert round(summary["arg_f1_micro"], 4) == round(4 / 7, 4)


def test_macro_argument_f1_averages_over_tools_and_skips_tools_without_arguments():
    rows = [
        _row([EMAIL], [EMAIL]),  # send_email F1 1.0
        _row([MAP], [call("show_map", query="wrong")]),  # show_map F1 0.0
        _row([call("turn_on_flashlight")], [call("turn_on_flashlight")]),  # no arguments
    ]
    summary = score_rows(rows)["summary"]
    assert summary["arg_f1_macro"] == 0.5
    assert round(summary["arg_f1_micro"], 4) == round(6 / 8, 4)
    assert summary["n_matched_calls"] == 3
    assert round(summary["arg_exact_match"], 4) == round(2 / 3, 4)


@pytest.mark.parametrize(
    ("tool", "key", "gold_value", "pred_value", "lenient_ok"),
    [
        ("create_calendar_event", "title", "Team Sync", "team sync", True),
        ("send_email", "body", "See you  soon ", "See you soon", True),
        ("create_contact", "phone_number", "+44 7700 900345", "+447700900345", True),
        ("create_calendar_event", "datetime", "2025-06-06T14:00:00", "2025-06-06t14:00", True),
        ("send_email", "to", "Ann@X.com", "ann@x.com", True),
        ("create_calendar_event", "title", "Team Sync", "Team Synk", False),
        ("create_calendar_event", "datetime", "2025-06-06T14:00:00", "2025-06-06T15:00:00", False),
    ],
)
def test_lenient_argument_match(tool, key, gold_value, pred_value, lenient_ok):
    gold, pred = call(tool, **{key: gold_value}), call(tool, **{key: pred_value})
    summary = score_rows([_row([gold], [pred])])["summary"]
    assert summary["arg_exact_match"] == 0.0  # strict always says no
    assert summary["arg_exact_match_lenient"] == float(lenient_ok)
    assert summary["exact_call_lenient"] == float(lenient_ok)
    assert summary["arg_f1_micro_lenient"] == float(lenient_ok)


def test_no_eos_and_command_cut_rates():
    rows = [
        EvalRow(gold=[MAP], pred=[MAP], raw="show_map()", fmt="function", no_eos=True, command_visible=False),
        EvalRow(gold=[MAP], pred=[MAP], raw="show_map()", fmt="function", command_visible=True),
    ]
    summary = score_rows(rows)["summary"]
    assert summary["no_eos_rate"] == 0.5
    assert "cap_hit_rate" not in summary
    assert summary["command_cut_rate"] == 0.5


def test_command_cut_rate_is_absent_when_no_row_reports_it():
    assert "command_cut_rate" not in score_rows([_row([MAP], [MAP])])["summary"]


def test_by_tag_splits_single_and_multi_automatically_and_uses_given_tags():
    rows = [
        _row([MAP], [MAP]),
        _row([EMAIL, CONTACT], [EMAIL]),
        EvalRow(gold=[MAP], pred=[], raw="", fmt="function", tags=("relative_date",)),
    ]
    by_tag = score_rows(rows)["by_tag"]
    assert by_tag["single"]["n"] == 2
    assert by_tag["single"]["exact_call"] == 0.5
    assert by_tag["multi"]["n"] == 1
    assert by_tag["multi"]["call_recall"] == 0.5
    assert by_tag["relative_date"]["n"] == 1
    assert by_tag["relative_date"]["tool_accuracy"] == 0.0


def test_per_tool_breakdown_and_macro_over_tools():
    rows = [
        _row([MAP], [MAP]),
        _row([MAP], [MAP]),
        _row([EMAIL], [call("show_map", query="x")]),
        _row([EMAIL], [EMAIL]),
    ]
    result = score_rows(rows)
    assert result["per_tool"]["show_map"]["n_gold_calls"] == 2
    assert result["per_tool"]["show_map"]["call_recall"] == 1.0
    assert result["per_tool"]["send_email"]["tool_recall"] == 0.5
    assert result["summary"]["macro_tool_recall"] == 0.75
    assert result["summary"]["macro_call_recall"] == 0.75


def test_confusion_matrix_on_single_call_rows_buckets_invented_and_missing_names():
    rows = [
        _row([MAP], [MAP]),
        EvalRow(gold=[MAP], pred=[], raw='{"name":"show_mam"', fmt="json"),
        EvalRow(gold=[EMAIL], pred=[], raw="garbage", fmt="json"),
        _row([EMAIL, CONTACT], [EMAIL]),  # multi-call rows are left out
    ]
    confusion = score_rows(rows)["confusion"]
    assert confusion == {
        "show_map": {"show_map": 1, "<invented>": 1},
        "send_email": {"<none>": 1},
    }


def test_name_level_precision_recall_uses_every_extracted_name():
    raw = '[{"name":"send_email","arguments":{"to":"a@x.com"}},{"name":"show_map","argum'
    row = EvalRow(gold=[EMAIL, CONTACT], pred=[broken(raw)], raw=raw, fmt="json")
    summary = score_rows([row])["summary"]
    assert summary["tool_name_precision"] == 0.5
    assert summary["tool_name_recall"] == 0.5


def test_name_level_counts_ignore_brackets_inside_function_style_arguments():
    gold = [call("show_map", query="Cafe (downtown)"), call("turn_on_flashlight")]
    raw = 'show_map(query="Cafe (downtown)")\nturn_on_flashlight()'
    row = EvalRow(gold=gold, pred=gold, raw=raw, fmt="function")
    summary = score_rows([row])["summary"]
    assert summary["tool_name_precision"] == 1.0
    assert summary["tool_name_recall"] == 1.0


def test_macro_argument_precision_recall_and_argument_counts():
    rows = [
        _row([EMAIL], [call("send_email", to="a@x.com", subject="Hi", body="See you", cc="z")]),  # P 3/4 R 1
        _row([MAP], [call("show_map")]),  # P 0/0 R 0/1
    ]
    summary = score_rows(rows)["summary"]
    assert summary["arg_precision_macro"] == 0.375  # (0.75 + 0) / 2
    assert summary["arg_recall_macro"] == 0.5  # (1 + 0) / 2
    assert (summary["n_pred_args"], summary["n_gold_args"]) == (4, 4)


def test_by_tag_summaries_include_macro_over_tools():
    by_tag = score_rows([_row([MAP], [MAP]), _row([EMAIL], [])])["by_tag"]
    assert by_tag["single"]["macro_tool_recall"] == 0.5


def test_size_tags_are_reserved():
    with pytest.raises(ValueError):
        score_rows([EvalRow(gold=[MAP], pred=[MAP], raw="", fmt="function", tags=("multi",))])


def test_exact_by_row_gives_one_verdict_per_row_strict_and_lenient():
    from babyactionlm.metrics_v2 import exact_by_row

    contact = call("create_contact", first_name="Lena", phone_number="+359 888")
    rows = [
        EvalRow(gold=[MAP], pred=[MAP], raw="", fmt="json"),
        EvalRow(gold=[contact], pred=[call("create_contact", first_name="lena", phone_number="+359888")], raw="", fmt="json"),
        EvalRow(gold=[MAP], pred=[MAP, MAP], raw="", fmt="json"),
        EvalRow(gold=[MAP], pred=[broken("x")], raw="x", fmt="json"),
    ]
    assert exact_by_row(rows) == [True, False, False, False]
    assert exact_by_row(rows, lenient=True) == [True, True, False, False]
