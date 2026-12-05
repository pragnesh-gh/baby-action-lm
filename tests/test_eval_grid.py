"""Tests for the grid's batch eval and run index (ticket 14, G14-2/G14-3), through eval_grid and write_run_index."""

import json
import math

import yaml

from babyactionlm.eval_grid import eval_grid, write_run_index
from babyactionlm.run_dir import write_selection


def _config(tmp_path, name):
    path = tmp_path / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "run_name": name,
                "base_model_dir": "models/x",
                "target_format": "func_v1",
                "train_seed": 1,
                "learning_rate": 1e-3,
                "runs_root": str(tmp_path / "runs"),
            }
        ),
        encoding="utf-8",
    )
    return path


def _log(tmp_path, name, text):
    run_dir = tmp_path / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train.log").write_text(text, encoding="utf-8")
    return run_dir


def _metrics_path(eval_root, run, ckpt):
    """Where evaluate_v2 writes a checkpoint's eval-split metrics."""
    return eval_root / run / ckpt / "eval" / "metrics.json"


def _index(tmp_path, configs):
    """Write the run index into tmp_path and return its rows."""
    return write_run_index(configs, tmp_path / "out" / "run_index.csv", eval_root=tmp_path / "eval")


def _session(start, end=None, code=0):
    text = f"\n=== 2026-11-29 {start} start outputs/configs/v2/grid/x.yaml ===\nsome training output\n"
    if end is not None:
        text += f"=== 2026-11-29 {end} exit {code} ===\n"
    return text


def test_index_gives_status_runtime_and_selection_per_run(tmp_path):
    configs = [_config(tmp_path, name) for name in ("done", "crashed", "killed", "waiting")]
    # done: killed once (no exit line), then resumed and finished in 5 min.
    done_dir = _log(tmp_path, "done", _session("01:00:00") + _session("02:00:00", "02:05:00"))
    write_selection(done_dir, {1: 0.9, 2: 0.5, 3: 0.6})
    _log(tmp_path, "crashed", _session("03:00:00", "03:02:30", code=1))
    _log(tmp_path, "killed", _session("04:00:00"))

    rows = {row["run"]: row for row in _index(tmp_path, configs)}

    assert rows["done"]["status"] == "complete"
    assert rows["done"]["runtime_min"] == 5.0  # the killed session has no exit line, so its time is unknown
    assert (rows["done"]["sessions"], rows["done"]["killed_sessions"]) == (2, 1)
    assert (rows["done"]["best_epoch"], rows["done"]["best_val_loss"], rows["done"]["last_val_loss"]) == (2, 0.5, 0.6)
    assert rows["crashed"]["status"] == "failed"
    assert rows["crashed"]["runtime_min"] == 2.5
    assert rows["killed"]["status"] == "incomplete"
    assert rows["waiting"]["status"] == "not started"
    assert rows["waiting"]["best_epoch"] is None


def test_diverged_runs_stay_in_the_index_and_are_flagged(tmp_path):
    # G14-2: diverged runs are kept and reported, not rerun.
    config = _config(tmp_path, "nan")
    write_selection(_log(tmp_path, "nan", _session("01:00:00", "01:01:00")), {1: 0.8, 2: math.nan, 3: math.nan})

    (row,) = _index(tmp_path, [config])

    assert row["status"] == "complete"
    assert row["nonfinite_val_loss"] is True
    assert row["best_epoch"] == 1


def test_index_reads_the_eval_exact_call_of_best_and_last(tmp_path):
    config = _config(tmp_path, "run")
    write_selection(_log(tmp_path, "run", _session("01:00:00", "01:01:00")), {1: 0.5, 2: 0.6})
    best = tmp_path / "eval" / "run" / "best" / "eval"
    best.mkdir(parents=True)
    (best / "metrics.json").write_text(json.dumps({"summary": {"exact_call": 0.75}}), encoding="utf-8")

    (row,) = _index(tmp_path, [config])

    assert row["best_eval_exact_call"] == 0.75
    assert row["last_eval_exact_call"] is None  # not evaluated yet


def test_run_index_csv_has_one_row_per_run_and_empty_cells_for_unknown_values(tmp_path):
    configs = [_config(tmp_path, "a"), _config(tmp_path, "b")]
    write_selection(_log(tmp_path, "b", _session("01:00:00", "01:03:00")), {1: 0.5, 2: 0.25})
    path = tmp_path / "out" / "run_index.csv"

    write_run_index(configs, path, eval_root=tmp_path / "eval")

    assert path.read_text(encoding="utf-8").splitlines() == [
        "run,status,runtime_min,sessions,killed_sessions,best_epoch,best_val_loss,last_val_loss,"
        "nonfinite_val_loss,best_eval_exact_call,last_eval_exact_call",
        "a,not started,0.0,0,0,,,,,,",
        "b,complete,3.0,1,0,2,0.25,0.25,False,,",
    ]


class FakeEvaluator:
    """Records (run, ckpt) calls; 'evaluates' by writing metrics.json, or fails for the given pairs."""

    def __init__(self, eval_root, fail=()):
        self.eval_root = eval_root
        self.fail = set(fail)
        self.calls = []

    def __call__(self, run_dir, ckpt, eval_root, log_path):
        self.calls.append((run_dir.name, ckpt))
        if (run_dir.name, ckpt) in self.fail:
            return 1
        path = _metrics_path(eval_root, run_dir.name, ckpt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"summary": {"exact_call": 0.5}}), encoding="utf-8")
        return 0


def test_eval_grid_evaluates_best_and_last_of_finished_runs_and_skips_existing_outputs(tmp_path):
    configs = [_config(tmp_path, name) for name in ("a", "b", "untrained")]
    write_selection(_log(tmp_path, "a", _session("01:00:00", "01:01:00")), {1: 0.5, 2: 0.6})
    write_selection(_log(tmp_path, "b", _session("01:00:00", "01:01:00")), {1: 0.5, 2: 0.6})
    already = _metrics_path(tmp_path / "eval", "a", "best")
    already.parent.mkdir(parents=True)
    already.write_text(json.dumps({"summary": {"exact_call": 0.9}}), encoding="utf-8")
    evaluator = FakeEvaluator(tmp_path / "eval")

    statuses = eval_grid(configs, eval_root=tmp_path / "eval", evaluate=evaluator)

    assert evaluator.calls == [("a", "last"), ("b", "best"), ("b", "last")]
    assert statuses == {
        ("a", "best"): "skipped",
        ("a", "last"): "done",
        ("b", "best"): "done",
        ("b", "last"): "done",
        ("untrained", "best"): "not trained",
        ("untrained", "last"): "not trained",
    }


def test_a_failed_eval_is_reported_and_the_loop_goes_on(tmp_path):
    configs = [_config(tmp_path, name) for name in ("a", "b")]
    for name in ("a", "b"):
        write_selection(_log(tmp_path, name, _session("01:00:00", "01:01:00")), {1: 0.5})
    evaluator = FakeEvaluator(tmp_path / "eval", fail={("a", "best")})

    statuses = eval_grid(configs, eval_root=tmp_path / "eval", evaluate=evaluator)

    assert statuses[("a", "best")] == "failed"
    assert statuses[("b", "last")] == "done"
    assert len(evaluator.calls) == 4


def test_a_run_that_finishes_while_the_grid_runs_is_still_evaluated(tmp_path):
    # Each run is checked when the loop reaches it, not once for all runs at the start.
    configs = [_config(tmp_path, name) for name in ("a", "b")]
    write_selection(_log(tmp_path, "a", _session("01:00:00", "01:01:00")), {1: 0.5})
    b_dir = _log(tmp_path, "b", _session("01:00:00"))
    evaluator = FakeEvaluator(tmp_path / "eval")

    def evaluate(run_dir, ckpt, eval_root, log_path):
        if (run_dir.name, ckpt) == ("a", "last"):
            write_selection(b_dir, {1: 0.4})  # run b finishes training meanwhile
        return evaluator(run_dir, ckpt, eval_root, log_path)

    statuses = eval_grid(configs, eval_root=tmp_path / "eval", evaluate=evaluate)

    assert evaluator.calls == [("a", "best"), ("a", "last"), ("b", "best"), ("b", "last")]
    assert statuses[("b", "best")] == statuses[("b", "last")] == "done"
