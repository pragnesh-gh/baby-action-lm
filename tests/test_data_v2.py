"""Tests for the v2 data layer: date line, validation split, subset tags (ticket 04)."""

import random
from collections import Counter

import pytest

from babyactionlm.data import (
    limit_rows,
    parse_date_line,
    split_from_config,
    split_train_validation,
    subset_tags,
    to_records,
)


def _developer(timestamp: str, weekday: str) -> str:
    return (
        f"Current date and time given in YYYY-MM-DDTHH:MM:SS format: {timestamp}\n"
        f"Day of week is {weekday}\n"
        "You are a model that can do function calling with the following functions\n"
    )


@pytest.mark.parametrize(
    ("timestamp", "weekday", "expected"),
    [
        ("2025-06-04T15:29:23", "Wednesday", "Date: 2025-06-04 (Wednesday) 15:29"),
        ("2024-08-18T20:15:44", "Sunday", "Date: 2024-08-18 (Sunday) 20:15"),
        ("2024-05-29T01:40:38", "Wednesday", "Date: 2024-05-29 (Wednesday) 01:40"),
        ("2024-11-22T21:49:04", "Friday", "Date: 2024-11-22 (Friday) 21:49"),
    ],
)
def test_parse_date_line_reads_the_developer_message(timestamp, weekday, expected):
    assert parse_date_line(_developer(timestamp, weekday)) == expected


@pytest.mark.parametrize(
    "content",
    [
        "Current date: 2026-04-28",
        "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2025-06-04T15:29:23\n",
        "Day of week is Friday\n",
        _developer("2025-13-04T15:29:23", "Wednesday"),
        _developer("2025-06-04T15:29:23", "Funday"),
    ],
)
def test_parse_date_line_raises_on_malformed_messages(content):
    with pytest.raises(ValueError):
        parse_date_line(content)


def _row(split, tools, command="cmd"):
    return {
        "metadata": split,
        "tools": [],
        "messages": [
            {"role": "developer", "content": _developer("2025-06-04T15:29:23", "Wednesday")},
            {"role": "user", "content": command},
            {"role": "assistant", "tool_calls": [{"function": {"name": t, "arguments": {}}} for t in tools]},
        ],
    }


def _split_fixture():
    rows = (
        [_row("train", ["show_map"]) for _ in range(20)]
        + [_row("train", ["send_email", "create_calendar_event"]) for _ in range(10)]
        + [_row("train", ["create_calendar_event", "send_email"]) for _ in range(10)]
        + [_row("train", ["turn_on_flashlight", "show_map"]) for _ in range(3)]
        + [_row("train", ["create_contact", "show_map", "turn_off_flashlight"]) for _ in range(2)]
        + [_row("eval", ["show_map"]) for _ in range(5)]
    )
    return to_records(rows)


def _tool_set(record):
    return tuple(sorted({c["function"]["name"] for c in record.messages[2]["tool_calls"]}))


def test_split_train_validation_stratifies_by_sorted_tool_set():
    train, validation = split_train_validation(_split_fixture())

    counts = Counter(_tool_set(record) for record in validation)
    # 10% per stratum; both call orders of calendar+email share one stratum of 20 rows.
    assert counts == {
        ("show_map",): 2,
        ("create_calendar_event", "send_email"): 2,
        ("show_map", "turn_on_flashlight"): 1,
    }
    # Strata under 3 rows stay entirely in train; eval rows are never used.
    assert sum(_tool_set(r) == ("create_contact", "show_map", "turn_off_flashlight") for r in train) == 2
    assert len(train) + len(validation) == 45
    assert {record.split for record in train + validation} == {"train"}
    assert not {r.id for r in train} & {r.id for r in validation}


def test_tiny_strata_do_not_change_the_draw_of_the_other_strata():
    # ("create_contact", "show_map", ...) sorts before ("show_map",), so a tiny stratum
    # that used up random numbers would change which show_map rows go to validation.
    show_maps = [_row("train", ["show_map"], command=f"map {i}") for i in range(20)]
    tiny = [_row("train", ["create_contact", "show_map"], command=f"tiny {i}") for i in range(2)]

    _, without_tiny = split_train_validation(to_records(show_maps))
    _, with_tiny = split_train_validation(to_records(tiny + show_maps))

    assert [r.messages[1]["content"] for r in with_tiny] == [r.messages[1]["content"] for r in without_tiny]


def test_split_train_validation_depends_only_on_split_seed():
    records = _split_fixture()

    random.seed(1)
    _, first = split_train_validation(records, split_seed=42)
    random.seed(2)
    _, second = split_train_validation(records, split_seed=42)
    _, other_seed = split_train_validation(records, split_seed=7)

    assert [r.id for r in first] == [r.id for r in second]
    assert [r.id for r in first] != [r.id for r in other_seed]


def _dated_row(command, with_datetime=True, extra_calls=0):
    args = {"title": "x", "datetime": "2025-06-06T14:00:00"} if with_datetime else {"query": "x"}
    name = "create_calendar_event" if with_datetime else "show_map"
    row = _row("train", [name] + ["turn_on_flashlight"] * extra_calls, command)
    row["messages"][2]["tool_calls"][0]["function"]["arguments"] = args
    return to_records([row])[0]


@pytest.mark.parametrize(
    "command",
    [
        "Schedule a team sync tomorrow at 2 PM.",
        "Set up lunch with Ana next Monday at noon.",
        "Book the dentist this Friday at 10:30 AM.",
        "Remind me about the review in two weeks, at 9.",
        "Add 'Call Jan' to my calendar next Tuesday; you may set it for 3pm.",
    ],
)
def test_relative_only_date_tags_rows_whose_command_has_no_absolute_date(command):
    assert subset_tags(_dated_row(command))["relative_only_date"] is True


@pytest.mark.parametrize(
    "command",
    [
        'Please set a reminder for "Team Sync" this Friday, June 6th, 2025, at 2 PM.',
        "Meeting on the 15th at 3pm.",
        "Schedule it for 6/12 at 10am.",
        "Event on 2025-06-12 at noon.",
        "Book the room for 2026-12-14T15:00:00.",
        "Dinner on May 3 at 7pm.",
        "Book a review for 3 May at 9am.",
        "Lunch Sept. 4 at noon.",
        "Call on the 1st of next month.",
    ],
)
def test_relative_only_date_is_false_when_the_command_names_an_absolute_date(command):
    assert subset_tags(_dated_row(command))["relative_only_date"] is False


def test_relative_only_date_needs_a_datetime_argument():
    assert subset_tags(_dated_row("Show me cafes near me tomorrow", with_datetime=False))["relative_only_date"] is False


def test_subset_tags_count_gold_calls():
    assert subset_tags(_dated_row("tomorrow at 2", extra_calls=0))["n_calls"] == 1
    assert subset_tags(_dated_row("tomorrow at 2", extra_calls=1))["n_calls"] == 2


def test_split_from_config_ignores_train_seed():
    records = _split_fixture()
    base = {"validation_source": "validation", "split_seed": 42}

    _, first = split_from_config(records, {**base, "train_seed": 1}, "validation_source")
    _, second = split_from_config(records, {**base, "train_seed": 3}, "validation_source")

    assert [r.id for r in first] == [r.id for r in second]
    assert [r.id for r in first] == [r.id for r in split_train_validation(records, split_seed=42)[1]]


def test_limit_rows_draws_a_seeded_sample_across_a_tool_sorted_split():
    # The real splits are sorted by tool; taking the first N rows saw only the first tools.
    records = to_records(
        [_row("train", [tool]) for tool in ("show_map", "send_email", "create_contact", "turn_on_flashlight") for _ in range(25)]
    )

    limited = limit_rows(records, 20, seed=42)

    assert len(limited) == 20
    assert {_tool_set(r) for r in limited} == {("show_map",), ("send_email",), ("create_contact",), ("turn_on_flashlight",)}
    positions = [records.index(r) for r in limited]
    assert positions == sorted(positions)  # dataset order kept
    assert limit_rows(records, 20, seed=42) == limited  # same seed, same rows
    assert limit_rows(records, 20, seed=7) != limited


def test_limit_rows_without_a_limit_or_above_the_size_keeps_every_row():
    records = _split_fixture()

    assert limit_rows(records, None, seed=42) == records
    assert limit_rows(records, len(records) + 5, seed=42) == records


def _run_config(tmp_path, **extra):
    from babyactionlm.run_dir import RunConfig

    return RunConfig(
        run_name="r", base_model_dir="models/x", target_format="func_v1", train_seed=1, learning_rate=1e-3,
        runs_root=str(tmp_path / "runs"), **extra,
    )


def _tool_rows(split, per_tool=25):
    tools = ("show_map", "send_email", "create_contact", "turn_on_flashlight")
    return [_row(split, [tool], command=f"{tool} {i}") for tool in tools for i in range(per_tool)]


def test_rows_for_run_gives_the_runs_own_split_and_the_official_eval_rows(tmp_path):
    from babyactionlm.data import rows_for_run

    records = to_records(_tool_rows("train") + _tool_rows("eval", per_tool=2))
    config = _run_config(tmp_path, split_seed=7, validation_size=0.2)

    train, validation = split_train_validation(records, validation_size=0.2, split_seed=7)
    assert rows_for_run(config, "train", records) == (train, 0)
    assert rows_for_run(config, "validation", records) == (validation, 0)
    assert rows_for_run(config, "eval", records).rows == [r for r in records if r.split == "eval"]
    with pytest.raises(ValueError, match="split"):
        rows_for_run(config, "dev", records)


def test_rows_for_run_reads_quoted_split_values_as_numbers(tmp_path):
    # A YAML config can quote a value ("0.2", "7"); the split converts it, as split_from_config does.
    from babyactionlm.data import rows_for_run

    records = to_records(_tool_rows("train"))
    quoted = _run_config(tmp_path, split_seed="7", validation_size="0.2")
    plain = _run_config(tmp_path, split_seed=7, validation_size=0.2)

    for split in ("train", "validation"):
        assert rows_for_run(quoted, split, records) == rows_for_run(plain, split, records)


def test_rows_for_run_excludes_then_limits_with_the_split_seed(tmp_path):
    # The limit draws from the rows left after the exclusions, so the order changes which rows are kept.
    import json

    from babyactionlm.data import rows_for_run

    records = to_records(_tool_rows("eval"))
    dropped = [records[i].id for i in range(0, 100, 3)]
    extra = records[1].id
    path = tmp_path / "exclusions.json"
    path.write_text(json.dumps({"main_exclusions": dropped, "ablation_extra_exclusions": [extra]}), encoding="utf-8")

    result = rows_for_run(_run_config(tmp_path, exclusions_path=str(path), eval_limit=20), "eval", records)
    left = [r for r in records if r.id not in dropped]
    assert result == (limit_rows(left, 20, seed=42), len(dropped))

    with_tools = rows_for_run(_run_config(tmp_path, exclusions_path=str(path), include_tool_list=True), "eval", records)
    assert with_tools.n_excluded == len(dropped) + 1 and extra not in {r.id for r in with_tools.rows}


def test_rows_for_run_limits_train_with_train_limit_and_the_other_splits_with_eval_limit(tmp_path):
    from babyactionlm.data import rows_for_run

    records = to_records(_tool_rows("train", per_tool=50))
    config = _run_config(tmp_path, train_limit=30, eval_limit=5)
    train, validation = split_train_validation(records)

    assert rows_for_run(config, "train", records).rows == limit_rows(train, 30, seed=42)
    assert rows_for_run(config, "validation", records).rows == limit_rows(validation, 5, seed=42)
