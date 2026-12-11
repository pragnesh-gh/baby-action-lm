"""Tests for the LR sweep choice (ticket 12, G12-1), through choose_lr and the CLI."""

import csv
import json

import pytest
import yaml

from babyactionlm.lr_sweep import choose_lr, main
from babyactionlm.run_dir import write_selection


def _fake_run(runs_root, lr, losses):
    run_dir = runs_root / f"sweep-lr{lr}"
    run_dir.mkdir(parents=True)
    config = {
        "run_name": run_dir.name,
        "base_model_dir": "models/newB",
        "target_format": "func_v1",
        "train_seed": 1,
        "learning_rate": lr,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    if losses is not None:
        write_selection(run_dir, losses)
    return run_dir


def _sweep(tmp_path, curves):
    """One finished fake run per LR; returns the run directories."""
    return [_fake_run(tmp_path / "runs", lr, losses) for lr, losses in curves.items()]


def test_cli_writes_choice_table_and_plot(tmp_path):
    runs = [
        _fake_run(tmp_path / "runs", 1e-4, {1: 0.60, 2: 0.50}),
        _fake_run(tmp_path / "runs", 3e-4, {1: 0.45, 2: 0.48}),
    ]
    out = tmp_path / "lr_sweep"

    main([*map(str, runs), "--output-dir", str(out)])

    choice = json.loads((out / "choice.json").read_text(encoding="utf-8"))
    assert choice["learning_rate"] == 3e-4
    assert choice["runs"] == {"0.0001": "sweep-lr0.0001", "0.0003": "sweep-lr0.0003"}
    with (out / "table.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["learning_rate"], row["best_epoch"], row["chosen"]) for row in rows] == [
        ("0.0001", "2", "no"),
        ("0.0003", "1", "yes"),
    ]
    with (out / "curves.csv").open(encoding="utf-8") as handle:
        curve_rows = [tuple(row.values()) for row in csv.DictReader(handle)]
    assert curve_rows == [
        ("0.0001", "1", "0.600000"),
        ("0.0001", "2", "0.500000"),
        ("0.0003", "1", "0.450000"),
        ("0.0003", "2", "0.480000"),
    ]
    assert (out / "curves.png").stat().st_size > 0


def test_cli_refuses_an_incomplete_run(tmp_path):
    runs = [
        _fake_run(tmp_path / "runs", 1e-4, {1: 0.60}),
        _fake_run(tmp_path / "runs", 3e-4, None),  # no selection.json yet
    ]

    with pytest.raises(SystemExit, match="not complete"):
        main([*map(str, runs), "--output-dir", str(tmp_path / "out")])
    # The function itself raises an error, not an exit.
    with pytest.raises(ValueError, match="not complete"):
        choose_lr(runs)


def test_cli_refuses_two_runs_with_the_same_lr(tmp_path):
    first = _fake_run(tmp_path / "a", 1e-4, {1: 0.60})
    second = _fake_run(tmp_path / "b", 1e-4, {1: 0.50})

    with pytest.raises(SystemExit, match="already given by"):
        main([str(first), str(second), "--output-dir", str(tmp_path / "out")])


def test_lr_with_lowest_best_epoch_validation_loss_wins(tmp_path):
    curves = {
        5e-5: {1: 0.90, 2: 0.60, 3: 0.55},
        3e-4: {1: 0.50, 2: 0.30, 3: 0.40},  # best epoch 2, even though last is worse
        1e-3: {1: 0.45, 2: 0.42, 3: 0.41},
    }

    choice = choose_lr(_sweep(tmp_path, curves)).choice

    assert choice["learning_rate"] == 3e-4
    assert choice["best_val_loss"] == 0.30
    assert choice["best_epoch"] == 2


def test_lower_lr_wins_when_within_one_percent_of_the_lowest_loss(tmp_path):
    curves = {
        1e-4: {1: 0.5049},  # 0.98% above the minimum: a tie
        3e-4: {1: 0.5000},
        1e-3: {1: 0.5200},
    }

    choice = choose_lr(_sweep(tmp_path, curves)).choice

    assert choice["learning_rate"] == 1e-4
    assert choice["lowest_loss_learning_rate"] == 3e-4
    assert choice["tied_learning_rates"] == [1e-4, 3e-4]


def test_lr_more_than_one_percent_worse_is_not_a_tie(tmp_path):
    curves = {
        1e-4: {1: 0.5060},  # 1.2% above the minimum
        3e-4: {1: 0.5000},
    }

    choice = choose_lr(_sweep(tmp_path, curves)).choice

    assert choice["learning_rate"] == 3e-4
    assert choice["tied_learning_rates"] == [3e-4]


def test_nan_epochs_are_ignored_when_scoring_an_lr(tmp_path):
    nan = float("nan")
    curves = {
        1e-3: {1: 0.50, 2: 0.30, 3: 0.31},
        3e-3: {1: 0.40, 2: nan, 3: 0.35},  # diverged for one epoch, then recovered
    }

    choice = choose_lr(_sweep(tmp_path, curves)).choice

    assert choice["learning_rate"] == 1e-3
    assert choice["diverged_learning_rates"] == []


def test_an_lr_with_no_finite_loss_is_diverged_and_never_chosen(tmp_path):
    nan, inf = float("nan"), float("inf")
    curves = {
        1e-3: {1: 0.50, 2: 0.30},
        3e-3: {1: nan, 2: inf},
    }

    choice = choose_lr(_sweep(tmp_path, curves)).choice

    assert choice["learning_rate"] == 1e-3
    assert choice["diverged_learning_rates"] == [3e-3]
