"""Tests for the v2 run-dir contract: config.yaml, selection.json, run state (ticket 06, G06-6/G07-4)."""

import json

import pytest
import yaml

from babyactionlm.run_dir import RunConfig, load_run_config


def _write(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


MINIMAL = {
    "run_name": "newB-func_v1-s1",
    "base_model_dir": "models/newB",
    "target_format": "func_v1",
    "train_seed": 1,
    "learning_rate": 1e-4,
}


def test_minimal_config_gets_the_grilled_protocol_defaults(tmp_path):
    config = load_run_config(_write(tmp_path / "c.yaml", MINIMAL))

    assert config == RunConfig(
        run_name="newB-func_v1-s1",
        base_model_dir="models/newB",
        target_format="func_v1",
        train_seed=1,
        learning_rate=1e-4,
        tokenizer_dir="models/newB",
        runs_root="runs",
        rope_scaling=None,
        include_tool_list=False,
        split_seed=42,
        validation_source="validation",
        validation_size=0.1,
        max_length=512,
        num_train_epochs=25,
        batch_size=32,
        warmup_ratio=0.05,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        exclusions_path=None,
        train_limit=None,
        eval_limit=None,
        train_subset=None,
        logging_steps=10,
    )
    assert config.run_dir.as_posix() == "runs/newB-func_v1-s1"


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown config key.*lerning_rate"):
        load_run_config(_write(tmp_path / "c.yaml", {**MINIMAL, "lerning_rate": 1e-4}))


@pytest.mark.parametrize("key", ["run_name", "base_model_dir", "target_format", "train_seed", "learning_rate"])
def test_missing_required_key_raises(tmp_path, key):
    data = {k: v for k, v in MINIMAL.items() if k != key}
    with pytest.raises(ValueError, match=f"missing.*{key}"):
        load_run_config(_write(tmp_path / "c.yaml", data))


def test_unset_learning_rate_raises_so_placeholder_grid_configs_cannot_run(tmp_path):
    with pytest.raises(ValueError, match="learning_rate"):
        load_run_config(_write(tmp_path / "c.yaml", {**MINIMAL, "learning_rate": None}))


def test_v1_target_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="target_format"):
        load_run_config(_write(tmp_path / "c.yaml", {**MINIMAL, "target_format": "json_v1"}))


def test_rope_scaling_and_tool_list_are_kept(tmp_path):
    config = load_run_config(
        _write(
            tmp_path / "c.yaml",
            {**MINIMAL, "rope_scaling": {"type": "linear", "factor": 4.0}, "include_tool_list": True},
        )
    )
    assert config.rope_scaling == {"type": "linear", "factor": 4.0}
    assert config.include_tool_list is True


def test_train_subset_is_kept(tmp_path):
    config = load_run_config(_write(tmp_path / "c.yaml", {**MINIMAL, "train_subset": {"n": 1000, "seed": 42}}))

    assert config.train_subset == {"n": 1000, "seed": 42}


@pytest.mark.parametrize(
    "subset",
    [{"n": 1000}, {"seed": 42}, {"n": 0, "seed": 42}, {"n": 1000, "seed": 42, "extra": 1}, 1000],
)
def test_malformed_train_subset_raises(tmp_path, subset):
    with pytest.raises(ValueError, match="train_subset"):
        load_run_config(_write(tmp_path / "c.yaml", {**MINIMAL, "train_subset": subset}))


def test_train_subset_and_train_limit_together_raise(tmp_path):
    # The subset is the experiment's training data; a smoke limit on top would silently shrink it.
    with pytest.raises(ValueError, match="train_subset.*train_limit"):
        load_run_config(_write(tmp_path / "c.yaml", {**MINIMAL, "train_subset": {"n": 10, "seed": 42}, "train_limit": 5}))


def test_config_round_trips_through_its_yaml_form(tmp_path):
    config = load_run_config(_write(tmp_path / "c.yaml", {**MINIMAL, "include_tool_list": True}))
    copy = _write(tmp_path / "copy.yaml", config.to_dict())

    assert load_run_config(copy) == config


def test_selection_picks_lowest_validation_loss_as_best_and_final_epoch_as_last(tmp_path):
    from babyactionlm.run_dir import read_selection, write_selection

    history = {1: 2.0, 2: 1.2, 3: 0.9, 4: 0.95, 5: 1.1}
    write_selection(tmp_path, history)

    assert read_selection(tmp_path) == {
        "best": "epoch_03",
        "last": "epoch_05",
        "best_val_loss": 0.9,
        "last_val_loss": 1.1,
        "val_loss_by_epoch": {"epoch_01": 2.0, "epoch_02": 1.2, "epoch_03": 0.9, "epoch_04": 0.95, "epoch_05": 1.1},
    }
    assert json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))["best"] == "epoch_03"


def test_selection_never_picks_a_nan_epoch_as_best(tmp_path):
    # G14-2 keeps diverged runs; NaN compares false, so a NaN epoch used to win min().
    from babyactionlm.run_dir import write_selection

    selection = write_selection(tmp_path, {1: float("nan"), 2: 0.7, 3: 0.5, 4: float("inf")})

    assert (selection["best"], selection["best_val_loss"], selection["last"]) == ("epoch_03", 0.5, "epoch_04")


def test_selection_of_a_run_with_no_finite_loss_falls_back_to_the_last_epoch(tmp_path):
    from babyactionlm.run_dir import write_selection

    selection = write_selection(tmp_path, {1: float("nan"), 2: float("nan")})

    assert selection["best"] == "epoch_02"


def test_selection_tie_goes_to_the_earlier_epoch(tmp_path):
    from babyactionlm.run_dir import read_selection, write_selection

    write_selection(tmp_path, {1: 1.0, 2: 0.5, 3: 0.5})

    assert read_selection(tmp_path)["best"] == "epoch_02"


def test_selection_rejects_an_empty_history(tmp_path):
    from babyactionlm.run_dir import write_selection

    with pytest.raises(ValueError, match="no validation loss"):
        write_selection(tmp_path, {})


def test_val_loss_by_epoch_reads_eval_entries_from_trainer_log_history():
    from babyactionlm.run_dir import val_loss_by_epoch

    log_history = [
        {"loss": 3.0, "epoch": 0.4, "step": 10},
        {"eval_loss": 2.5, "epoch": 1.0, "step": 25},
        {"loss": 2.0, "epoch": 1.6, "step": 40},
        {"eval_loss": 1.75, "epoch": 2.0, "step": 50},
        {"train_runtime": 9.0, "epoch": 2.0, "step": 50},
    ]

    assert val_loss_by_epoch(log_history) == {1: 2.5, 2: 1.75}
