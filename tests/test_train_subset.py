"""Tests for the low-data comparison's fixed training subset (ticket 14, GLOSSARY: low-data comparison)."""

import json

import pytest

from babyactionlm.data import rows_for_run, to_records
from babyactionlm.run_dir import RunConfig
from babyactionlm.train_v2 import TRAIN_SUBSET_IDS, record_train_subset

TOOLS = ("show_map", "send_email", "create_contact", "turn_on_flashlight")


def _records(per_tool=30):
    rows = [
        {
            "metadata": "train",
            "tools": [],
            "messages": [
                {"role": "developer", "content": "dev"},
                {"role": "user", "content": f"{tool} {i}"},
                {"role": "assistant", "tool_calls": [{"function": {"name": tool, "arguments": {}}}]},
            ],
        }
        for tool in TOOLS
        for i in range(per_tool)
    ]
    return to_records(rows)


def _config(tmp_path, subset, name="lowdata"):
    return RunConfig(
        run_name=name, base_model_dir="models/x", target_format="func_v1", train_seed=1,
        learning_rate=1e-3, runs_root=str(tmp_path / "runs"), train_subset=subset,
    )


def test_subset_keeps_n_rows_and_records_their_ids_in_the_run_dir(tmp_path):
    config = _config(tmp_path, {"n": 10, "seed": 42})

    kept = rows_for_run(config, "train", _records()).rows
    record_train_subset(kept, config)

    assert len(kept) == 10
    saved = json.loads((config.run_dir / TRAIN_SUBSET_IDS).read_text(encoding="utf-8"))
    assert saved == {"n": 10, "seed": 42, "ids": [record.id for record in kept]}


def test_every_run_with_the_same_subset_seed_trains_on_the_same_rows(tmp_path):
    # new B and random-init, seeds 1-3, all share subset seed 42: the training rows must match.
    first = rows_for_run(_config(tmp_path, {"n": 10, "seed": 42}, "lowdata-newB-s1"), "train", _records()).rows
    second = rows_for_run(_config(tmp_path, {"n": 10, "seed": 42}, "lowdata-random-s3"), "train", _records()).rows
    other = rows_for_run(_config(tmp_path, {"n": 10, "seed": 7}, "other"), "train", _records()).rows

    assert [r.id for r in first] == [r.id for r in second]
    assert [r.id for r in other] != [r.id for r in first]


def test_without_a_subset_every_train_row_is_kept_and_nothing_is_written(tmp_path):
    config = _config(tmp_path, None)

    kept = rows_for_run(config, "train", _records()).rows
    record_train_subset(kept, config)

    assert len(kept) == 120 - len(rows_for_run(config, "validation", _records()).rows) == 108
    assert not (config.run_dir / TRAIN_SUBSET_IDS).exists()


def test_the_subset_applies_to_train_rows_only(tmp_path):
    with_subset = _config(tmp_path, {"n": 10, "seed": 42})

    assert rows_for_run(with_subset, "validation", _records()) == rows_for_run(_config(tmp_path, None), "validation", _records())


def test_a_resumed_run_whose_subset_changed_fails_loudly(tmp_path):
    config = _config(tmp_path, {"n": 10, "seed": 42})
    kept = rows_for_run(config, "train", _records()).rows
    record_train_subset(kept, config)

    record_train_subset(kept, config)  # same rows on resume: fine
    with pytest.raises(ValueError, match="subset"):
        record_train_subset(rows_for_run(config, "train", _records(per_tool=25)).rows, config)  # the split changed
