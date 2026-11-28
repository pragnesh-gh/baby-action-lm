"""The ticket 03 rescoring helpers in scripts/rescore_v1_v2.py."""

import importlib.util
from pathlib import Path

from babyactionlm.schema import ToolCall

SPEC = importlib.util.spec_from_file_location("rescore_v1_v2", Path(__file__).parents[1] / "scripts" / "rescore_v1_v2.py")
rescore = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rescore)
eval_row_from_prediction = rescore.eval_row_from_prediction
functiongemma_calls = rescore.functiongemma_calls
majority_rows = rescore.majority_rows
majority_tool = rescore.majority_tool
random_expectation = rescore.random_expectation
tokenizer_ceiling = rescore.tokenizer_ceiling

TWO_GOLD = [
    {"name": "turn_on_flashlight", "arguments": {}},
    {"name": "send_email", "arguments": {"to": "a@b.com", "subject": "Hi"}},
]


def test_dsl_prediction_becomes_an_eval_row_with_every_gold_call():
    row = {"raw_text": "tool=send_email;to=a%40b.com;subject=Hi", "gold_calls": TWO_GOLD,
           "hit_cap": False, "command_visible": False}

    eval_row = eval_row_from_prediction(row, "dsl_v1")

    assert eval_row.fmt == "dsl"
    assert [g.name for g in eval_row.gold] == ["turn_on_flashlight", "send_email"]
    assert len(eval_row.pred) == 1
    assert eval_row.pred[0].name == "send_email"
    assert eval_row.pred[0].arguments == {"to": "a@b.com", "subject": "Hi"}
    assert eval_row.command_visible is False


def test_cut_off_json_prediction_keeps_its_raw_text_but_does_not_parse():
    row = {"raw_text": '{"name": "send_email", "arguments": {"to": "a@b', "gold_calls": TWO_GOLD[1:],
           "hit_cap": True, "command_visible": True}

    eval_row = eval_row_from_prediction(row, "json_v1")

    assert eval_row.fmt == "json"
    assert eval_row.raw.startswith('{"name": "send_email"')
    assert eval_row.no_eos is True  # v1 rows that used the whole cap never emitted EOS in time
    assert len(eval_row.pred) == 1
    assert not eval_row.pred[0].parsed
    assert eval_row.gold == [ToolCall(name="send_email", arguments={"to": "a@b.com", "subject": "Hi"})]


FG_PREFIX = "model='functiongemma:270m' done=True message=Message(role='assistant', content='', thinking=None, images=None, tool_name=None, "


def test_functiongemma_response_yields_every_call_with_its_arguments():
    response = FG_PREFIX + (
        "tool_calls=[ToolCall(function=Function(name='create_calendar_event', "
        "arguments={'datetime': '2024-06-14T12:00:00', 'title': \"Bob's (Q4) Report\"})), "
        "ToolCall(function=Function(name='open_wifi_settings', arguments={}))])"
    )

    calls = functiongemma_calls(response)

    assert [(c.name, c.arguments) for c in calls] == [
        ("create_calendar_event", {"datetime": "2024-06-14T12:00:00", "title": "Bob's (Q4) Report"}),
        ("open_wifi_settings", {}),
    ]
    assert all(c.parsed for c in calls)


def test_functiongemma_refusal_yields_no_calls():
    response = FG_PREFIX.replace("content=''", "content='I cannot (sorry) help.'") + "tool_calls=None)"

    assert functiongemma_calls(response) == []


def _call(name, **arguments):
    return ToolCall(name=name, arguments=arguments)


def test_majority_tool_is_the_most_common_gold_tool():
    golds = [[_call("send_email")], [_call("show_map"), _call("send_email")], [_call("show_map")], [_call("send_email")]]

    assert majority_tool(golds) == "send_email"


def test_majority_rows_always_predict_that_tool_with_no_arguments():
    golds = [[_call("show_map", query="x")], [_call("send_email", to="a")]]

    rows = majority_rows(golds, "show_map")

    assert [r.gold for r in rows] == golds
    assert all(r.pred == [_call("show_map")] for r in rows)
    assert all(r.raw == '{"name": "show_map", "arguments": {}}' and r.fmt == "json" for r in rows)


def test_random_tool_expectation_counts_every_gold_tool_in_v2_and_the_first_in_v1():
    golds = [[_call("show_map")], [_call("show_map"), _call("send_email")]]

    expected = random_expectation(golds)

    assert expected["tool_accuracy_v1"] == 1 / 7
    assert expected["tool_accuracy_v2"] == (1 / 7 + 2 / 7) / 2


def _lowercase_round_trip(text):
    return text.lower()


def test_tokenizer_ceiling_loses_mixed_case_under_strict_but_not_lenient_matching():
    golds = [[_call("send_email", to="Ana@X.com")], [_call("turn_on_flashlight")]]
    targets = ['{"name":"send_email","arguments":{"to":"Ana@X.com"}}', '{"name":"turn_on_flashlight","arguments":{}}']

    ceiling = tokenizer_ceiling(golds, targets, "json_v1", _lowercase_round_trip)

    assert ceiling["v1_exact"] == 0.5
    assert ceiling["v2_exact"] == 0.5
    assert ceiling["v2_exact_lenient"] == 1.0


def test_tokenizer_ceiling_never_reaches_multi_call_rows_in_one_call_formats():
    golds = [[_call("turn_on_flashlight"), _call("open_wifi_settings")]]
    targets = ["tool=turn_on_flashlight"]

    ceiling = tokenizer_ceiling(golds, targets, "dsl_v1", lambda text: text)

    assert ceiling["v1_exact"] == 1.0
    assert ceiling["v2_exact"] == 0.0
    assert ceiling["v2_exact_lenient"] == 0.0
