"""The data report's per-tool counts and the report's dataset table (scripts/data_report.py)."""

import importlib.util
from pathlib import Path

from babyactionlm.data import to_records

SPEC = importlib.util.spec_from_file_location("data_report", Path(__file__).parents[1] / "scripts" / "data_report.py")
data_report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data_report)

DEVELOPER = "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2025-06-04T09:00:00\nDay of week is Wednesday"


def _record(calls, split="train"):
    row = {
        "metadata": split,
        "tools": [],
        "messages": [
            {"role": "developer", "content": DEVELOPER},
            {"role": "user", "content": "do it"},
            {"role": "assistant", "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]},
        ],
    }
    return to_records([row])[0]


def test_split_stats_counts_gold_calls_per_tool():
    records = [
        _record([("show_map", {"query": "park"}), ("turn_on_flashlight", {})]),
        _record([("show_map", {"query": "zoo"})]),
    ]
    stats = data_report.split_stats(records)
    assert stats["tool_calls"] == {"show_map": 2, "turn_on_flashlight": 1}
    assert stats["n_calls"] == {"1": 1, "2": 1}


def test_dataset_rows_give_calls_per_tool_and_rows_per_call_count():
    report = {
        "splits": {
            "train_grid": {"rows": 3, "n_calls": {"1": 2, "2": 1}, "tool_calls": {"show_map": 3, "open_wifi_settings": 1}},
            "eval": {"rows": 1, "n_calls": {"1": 1}, "tool_calls": {"show_map": 1}},
        }
    }
    rows = {r["item"]: (r["train_grid"], r["eval"]) for r in data_report.dataset_rows(report)}
    assert rows["calls:show_map"] == (3, 1)
    assert rows["calls:open_wifi_settings"] == (1, 0)
    assert rows["calls:all"] == (4, 1)
    assert rows["rows_with_calls:2"] == (1, 0)
    assert rows["rows:all"] == (3, 1)
