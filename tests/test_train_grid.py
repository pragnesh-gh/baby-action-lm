"""Tests for the sequential, resumable train grid (ticket 06)."""

import pytest
import yaml

from babyactionlm.run_dir import write_selection
from babyactionlm.train_grid import run_grid, train_grid


def _config(tmp_path, name):
    path = tmp_path / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "run_name": name,
                "base_model_dir": "models/x",
                "target_format": "json_v2",
                "train_seed": 1,
                "learning_rate": 1e-4,
                "runs_root": str(tmp_path / "runs"),
            }
        ),
        encoding="utf-8",
    )
    return path


class FakeTrainer:
    """Records which configs it trained; 'finishes' a run by writing selection.json."""

    def __init__(self, runs_root, fail=()):
        self.runs_root = runs_root
        self.fail = set(fail)
        self.calls = []

    def __call__(self, config_path, log_path):
        name = config_path.stem
        self.calls.append(name)
        log_path.write_text("log\n", encoding="utf-8")
        if name in self.fail:
            return 1
        write_selection(self.runs_root / name, {1: 1.0})
        return 0


def test_grid_runs_configs_in_order_and_logs_each_run(tmp_path):
    configs = [_config(tmp_path, "a"), _config(tmp_path, "b")]
    trainer = FakeTrainer(tmp_path / "runs")

    statuses = train_grid(configs, train_one=trainer)

    assert trainer.calls == ["a", "b"]
    assert statuses == {"a": "done", "b": "done"}
    assert (tmp_path / "runs" / "a" / "train.log").exists()


def test_grid_skips_runs_that_already_have_a_selection(tmp_path):
    configs = [_config(tmp_path, "a"), _config(tmp_path, "b")]
    write_selection(tmp_path / "runs" / "a", {1: 1.0})
    trainer = FakeTrainer(tmp_path / "runs")

    statuses = train_grid(configs, train_one=trainer)

    assert trainer.calls == ["b"]
    assert statuses == {"a": "skipped", "b": "done"}


def test_a_failed_run_does_not_stop_the_grid(tmp_path):
    configs = [_config(tmp_path, "a"), _config(tmp_path, "b")]
    trainer = FakeTrainer(tmp_path / "runs", fail={"a"})

    statuses = train_grid(configs, train_one=trainer)

    assert trainer.calls == ["a", "b"]
    assert statuses == {"a": "failed", "b": "done"}


def test_a_run_that_exits_cleanly_without_a_selection_counts_as_failed(tmp_path):
    configs = [_config(tmp_path, "a")]

    statuses = train_grid(configs, train_one=lambda config_path, log_path: 0)

    assert statuses == {"a": "failed"}


def test_invalid_config_fails_before_anything_trains(tmp_path):
    import pytest

    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"run_name": "bad"}), encoding="utf-8")
    trainer = FakeTrainer(tmp_path / "runs")

    with pytest.raises(ValueError, match="bad.yaml"):
        train_grid([_config(tmp_path, "a"), bad], train_one=trainer)
    assert trainer.calls == []


def test_run_grid_runs_any_jobs_and_prints_a_line_per_step(capsys, monkeypatch):
    # The same runner serves other grids, e.g. one job per (run, checkpoint).
    clock = iter([100.0, 107.4, 200.0, 262.6])  # start and end of each job that runs
    monkeypatch.setattr("babyactionlm.train_grid.time.monotonic", lambda: next(clock))
    done = {("a", "best")}
    jobs = [(("a", "best"), "ab"), (("a", "last"), "al"), (("b", "best"), "bb")]

    def run_one(job):
        if job == "bb":
            return 1
        done.add(("a", "last"))
        return 0

    statuses = run_grid(
        jobs, run_one, lambda job: {"ab": ("a", "best"), "al": ("a", "last")}.get(job) in done,
        action="eval", tag="eval_grid", label=" ".join,
    )

    assert statuses == {("a", "best"): "skipped", ("a", "last"): "done", ("b", "best"): "failed"}
    assert capsys.readouterr().out.splitlines() == [
        "[eval_grid] skip a best (complete)",
        "[eval_grid] eval a last",
        "[eval_grid] done a last in 7s",
        "[eval_grid] eval b best",
        "[eval_grid] failed b best in 63s",
    ]


def test_the_run_dir_is_made_before_the_start_line(tmp_path, capsys):
    # A run dir that cannot be made stops the grid before the run is announced.
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "a").write_text("a file, not a folder", encoding="utf-8")

    with pytest.raises(FileExistsError):
        train_grid([_config(tmp_path, "a")], FakeTrainer(tmp_path / "runs"))
    assert capsys.readouterr().out == ""
