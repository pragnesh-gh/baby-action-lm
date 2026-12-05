"""Evaluate every grid run and write the run index (ticket 14).

For each config, ``evaluate_v2`` evaluates the run's best and last checkpoints on the eval split
only. Each checkpoint runs in its own subprocess and appends its output to ``<run_dir>/eval.log``.
The command skips a checkpoint whose ``metrics.json`` exists and a run without ``selection.json``,
so you can run it again at any time.

Then the run index CSV gets one row per config: status, training runtime, best epoch,
best/last validation loss, a NaN/inf validation-loss flag, and the eval exact-call of best
and last. Diverged runs stay in the index: they are reported, not run again.

Usage (repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python -m babyactionlm.eval_grid outputs/configs/v2/grid/*.yaml
    python -m babyactionlm.eval_grid outputs/configs/v2/grid/*.yaml --index-only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from babyactionlm.files import write_csv
from babyactionlm.run_dir import RunConfig, epoch_number, is_complete, load_run_config, read_selection
from babyactionlm.train_grid import LOG_TIME_FORMAT, run_grid

CKPTS = ("best", "last")
EVAL_SPLIT = "eval"
DEFAULT_EVAL_ROOT = Path("outputs/eval")
DEFAULT_INDEX = Path("results/grid/run_index.csv")
INDEX_COLUMNS = (
    "run",
    "status",
    "runtime_min",
    "sessions",
    "killed_sessions",
    "best_epoch",
    "best_val_loss",
    "last_val_loss",
    "nonfinite_val_loss",
    "best_eval_exact_call",
    "last_eval_exact_call",
)

_SESSION_RE = re.compile(r"^=== (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (start .*|exit (-?\d+)) ===$")


def _sessions(log_path: Path) -> list[tuple[datetime, datetime | None, int | None]]:
    """Read ``train_grid``'s session markers: (start, end, exit code); end/code are None if the session was killed."""
    if not log_path.exists():
        return []
    sessions: list[tuple[datetime, datetime | None, int | None]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _SESSION_RE.match(line.strip())
        if not match:
            continue
        stamp = datetime.strptime(match.group(1), LOG_TIME_FORMAT)
        if match.group(3) is None:
            sessions.append((stamp, None, None))
        elif sessions and sessions[-1][1] is None:
            sessions[-1] = (sessions[-1][0], stamp, int(match.group(3)))
    return sessions


def _eval_metrics_path(eval_root: str | Path, run_name: str, ckpt: str) -> Path:
    """Where ``evaluate_v2`` writes a checkpoint's eval-split metrics."""
    return Path(eval_root) / run_name / ckpt / EVAL_SPLIT / "metrics.json"


def _exact_call(path: Path) -> float | None:
    """The eval exact-call from a metrics.json, or None if it was not evaluated yet."""
    if not path.exists():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["summary"]["exact_call"])


def _status(run_dir: Path, sessions: list) -> str:
    """complete (selection.json), failed (last session exited non-zero), incomplete, or not started."""
    if is_complete(run_dir):
        return "complete"
    if not sessions:
        return "not started"
    if sessions[-1][2] not in (None, 0):
        return "failed"
    return "incomplete"


def _build_run_index(config_paths: Sequence[str | Path], eval_root: str | Path) -> list[dict[str, Any]]:
    """One index row per config, in config order; a value that is not known yet is None.

    ``runtime_min`` sums the sessions that reached their exit line; a killed session has no
    end time, so its time is not counted and ``killed_sessions`` says the runtime is a lower
    bound. ``nonfinite_val_loss`` means some epoch's validation loss was NaN/inf.
    """
    rows = []
    for path in config_paths:
        config = load_run_config(path)
        run_dir = config.run_dir
        sessions = _sessions(run_dir / "train.log")
        seconds = sum((end - start).total_seconds() for start, end, _ in sessions if end is not None)
        row: dict[str, Any] = {
            "run": config.run_name,
            "status": _status(run_dir, sessions),
            "runtime_min": round(seconds / 60, 1),
            "sessions": len(sessions),
            "killed_sessions": sum(end is None for _, end, _ in sessions),
            "best_epoch": None,
            "best_val_loss": None,
            "last_val_loss": None,
            "nonfinite_val_loss": None,
        }
        if row["status"] == "complete":
            selection = read_selection(run_dir)
            losses = [float(loss) for loss in selection["val_loss_by_epoch"].values()]
            row.update(
                best_epoch=epoch_number(selection["best"]),
                best_val_loss=float(selection["best_val_loss"]),
                last_val_loss=float(selection["last_val_loss"]),
                nonfinite_val_loss=not all(math.isfinite(loss) for loss in losses),
            )
        for ckpt in CKPTS:
            row[f"{ckpt}_eval_exact_call"] = _exact_call(_eval_metrics_path(eval_root, config.run_name, ckpt))
        rows.append(row)
    return rows


def write_run_index(
    config_paths: Sequence[str | Path], path: str | Path, eval_root: str | Path = DEFAULT_EVAL_ROOT
) -> list[dict[str, Any]]:
    """Write the run index CSV (one row per config, ``INDEX_COLUMNS``) and return its rows.

    A value that is not known yet (no selection.json, no eval metrics) is None in the rows and
    an empty cell in the CSV.
    """
    rows = _build_run_index(config_paths, eval_root)
    write_csv(path, [{key: row[key] for key in INDEX_COLUMNS} for row in rows], INDEX_COLUMNS)
    return rows


Evaluate = Callable[[Path, str, Path, Path], int]


def evaluate_in_subprocess(run_dir: Path, ckpt: str, eval_root: Path, log_path: Path) -> int:
    """Evaluate one checkpoint on the eval split in a child process, appending its output to log_path."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    command = [
        sys.executable, "-m", "babyactionlm.evaluate_v2",
        "--run", str(run_dir), "--ckpt", ckpt, "--split", EVAL_SPLIT, "--out-root", str(eval_root),
    ]  # fmt: skip
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime(LOG_TIME_FORMAT)} eval {ckpt} ===\n")
        log.flush()
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        log.write(f"=== {time.strftime(LOG_TIME_FORMAT)} eval {ckpt} exit {result.returncode} ===\n")
    return result.returncode


def eval_grid(
    config_paths: Sequence[str | Path],
    eval_root: str | Path = DEFAULT_EVAL_ROOT,
    evaluate: Evaluate = evaluate_in_subprocess,
) -> dict[tuple[str, str], str]:
    """Evaluate best and last of every finished run; return {(run, ckpt): status}.

    Status is "done", "failed", "skipped" (metrics.json already exists) or "not trained"
    (no selection.json yet). A run is checked when the loop reaches it, so a run that finishes
    training while the grid runs is still evaluated. Each checkpoint of a finished run goes
    through ``run_grid``, so a failed checkpoint does not stop the loop. All configs load
    first, so an error in a config stops the command before any eval.
    """
    eval_root = Path(eval_root)
    configs = [load_run_config(path) for path in config_paths]

    def run_one(job: tuple[RunConfig, str]) -> int:
        """Evaluate one checkpoint; its output goes to the run's eval.log."""
        config, ckpt = job
        return evaluate(config.run_dir, ckpt, eval_root, config.run_dir / "eval.log")

    def is_done(job: tuple[RunConfig, str]) -> bool:
        """A checkpoint is evaluated once its metrics.json exists."""
        config, ckpt = job
        return _eval_metrics_path(eval_root, config.run_name, ckpt).exists()

    statuses: dict[tuple[str, str], str] = {}
    for config in configs:
        for ckpt in CKPTS:
            key = (config.run_name, ckpt)
            if not is_complete(config.run_dir):
                statuses[key] = "not trained"
                continue
            job = (key, (config, ckpt))
            statuses.update(run_grid([job], run_one, is_done, action="eval", tag="eval_grid", label=_label))
    return statuses


def _label(key: tuple[str, str]) -> str:
    """The printed name of a checkpoint: ``<run> <ckpt>``."""
    run, ckpt = key
    return f"{run} {ckpt}"


def main(argv: list[str] | None = None) -> None:
    """Evaluate the grid (unless --index-only), then write the run index; exit 1 if an eval failed."""
    parser = argparse.ArgumentParser(description="Evaluate best/last of every grid run on the eval split; write the run index.")
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="run index CSV to write")
    parser.add_argument("--index-only", action="store_true", help="only refresh the run index, evaluate nothing")
    args = parser.parse_args(argv)

    statuses = {} if args.index_only else eval_grid(args.configs, eval_root=args.eval_root)
    rows = write_run_index(args.configs, args.index, eval_root=args.eval_root)
    counts = {status: sum(row["status"] == status for row in rows) for status in ("complete", "failed", "incomplete", "not started")}
    print(f"[eval_grid] index {args.index}: " + ", ".join(f"{n} {status}" for status, n in counts.items()))
    if "failed" in statuses.values():
        sys.exit(1)


if __name__ == "__main__":
    main()
