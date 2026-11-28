"""Round-trip every Mobile Actions row through both v2 target formats (v2 ticket 05).

Needs the cached `google/mobile-actions` dataset; skipped when it is not cached. The counts
(9,654 rows; 4 / 3 / 8 special-character rows) pin the dataset snapshot the ticket audited.
"""

import pytest

from babyactionlm.data import gold_calls, load_mobile_actions
from babyactionlm.metrics_v2 import EvalRow, score_rows
from babyactionlm.target_formats import TARGET_FORMATS, target_format


def same_name_and_arguments(pred, gold):
    """True when pred parsed cleanly into gold's names and arguments (gold `raw` holds the dataset dict)."""
    return [(c.name, c.arguments, c.parse_error) for c in pred] == [(c.name, c.arguments, None) for c in gold]


@pytest.fixture(scope="module")
def golds():
    try:
        records = load_mobile_actions("train")  # the HF "train" split holds both train and eval rows
    except (ConnectionError, FileNotFoundError, OSError) as exc:
        pytest.skip(f"Mobile Actions dataset not cached: {exc}")
    return {record.id: gold_calls(record) for record in records}


@pytest.mark.parametrize("fmt", TARGET_FORMATS)
def test_every_row_round_trips_with_zero_drops(golds, fmt):
    selected = target_format(fmt)
    assert len(golds) == 9654
    failures = [
        row_id for row_id, calls in golds.items() if not same_name_and_arguments(selected.parse(selected.render(calls)), calls)
    ]
    assert failures == []


@pytest.mark.parametrize("fmt", TARGET_FORMATS)
def test_score_rows_reads_tool_names_from_both_v2_formats(golds, fmt):
    selected = target_format(fmt)
    rows = [EvalRow(gold=calls, pred=[], raw=selected.render(calls), fmt=selected.metrics_format) for calls in golds.values()]
    result = score_rows(rows)
    assert result["summary"]["tool_accuracy"] == 1.0
    assert result["summary"]["tool_name_precision"] == result["summary"]["tool_name_recall"] == 1.0
    # On single-call rows the first name is the gold tool itself.
    assert all(set(counts) == {gold} for gold, counts in result["confusion"].items())


@pytest.mark.parametrize("fmt", TARGET_FORMATS)
def test_the_tool_name_of_a_multi_call_row_is_its_first_call(golds, fmt):
    # Gold is the first call only: a reader that took any later call's name scores below 1.
    selected = target_format(fmt)
    multi = [calls for calls in golds.values() if len(calls) > 1]
    assert any(calls[-1].name != calls[0].name for calls in multi)
    rows = [EvalRow(gold=calls[:1], pred=[], raw=selected.render(calls), fmt=selected.metrics_format) for calls in multi]
    assert score_rows(rows)["summary"]["tool_accuracy"] == 1.0


def _rows_with(golds, tool, key, needle):
    return {
        row_id: call
        for row_id, calls in golds.items()
        for call in calls
        if call.name == tool and needle in call.arguments.get(key, "")
    }


@pytest.mark.parametrize(
    ("tool", "key", "needle", "expected"),
    [("show_map", "query", '"', 4), ("send_email", "body", "\n", 3), ("send_email", "body", ";", 8)],
)
def test_known_special_character_rows_round_trip(golds, tool, key, needle, expected):
    rows = _rows_with(golds, tool, key, needle)
    assert len(rows) == expected
    for call in rows.values():
        for fmt in TARGET_FORMATS:
            selected = target_format(fmt)
            assert same_name_and_arguments(selected.parse(selected.render([call])), [call])
        assert "\n" not in target_format("func_v1").render([call])
