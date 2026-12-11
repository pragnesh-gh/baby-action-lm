"""Run a list of v2 fine-tuning configs one after another.

Resumable: a run with ``selection.json`` is skipped, and a partial run resumes from its
latest epoch (``train_v2`` handles that). Each run is a separate subprocess, so a crash or
CUDA OOM in one run cannot take the grid down; its output goes to ``<run_dir>/train.log``.

Usage (repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python -m babyactionlm.train_grid outputs/configs/v2/lr_sweep/*.yaml
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Hashable, Sequence, TypeVar

from babyactionlm.run_dir import is_complete, load_run_config

Key = TypeVar("Key", bound=Hashable)
Job = TypeVar("Job")
TrainOne = Callable[[Path, Path], int]
LOG_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def run_grid(
    jobs: Sequence[tuple[Key, Job]],
    run_one: Callable[[Job], int],
    is_done: Callable[[Job], bool],
    *,
    action: str,
    tag: str,
    label: Callable[[Key], str] = str,
    prepare: Callable[[Job], None] | None = None,
) -> dict[Key, str]:
    """Run each job in order unless it is done already; return {key: "done" | "skipped" | "failed"}.

    ``run_one`` returns an exit code. A job is "done" only if the code is 0 and ``is_done`` is then
    true. A failed job does not stop the grid. ``prepare`` (if given) runs before the start
    line and the timer. Each job prints a start line and an end line with its time, as
    ``[<tag>] <action> <label>``.
    """
    statuses: dict[Key, str] = {}
    for key, job in jobs:
        name = label(key)
        if is_done(job):
            statuses[key] = "skipped"
            print(f"[{tag}] skip {name} (complete)", flush=True)
            continue
        if prepare is not None:
            prepare(job)
        print(f"[{tag}] {action} {name}", flush=True)
        started = time.monotonic()
        code = run_one(job)
        statuses[key] = "done" if code == 0 and is_done(job) else "failed"
        print(f"[{tag}] {statuses[key]} {name} in {time.monotonic() - started:.0f}s", flush=True)
    return statuses


def train_in_subprocess(config_path: Path, log_path: Path) -> int:
    """Train one config in a child Python process, appending its output to log_path.

    The start and exit marker lines use ``LOG_TIME_FORMAT``; ``eval_grid`` parses them to get the run time.
    """
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime(LOG_TIME_FORMAT)} start {config_path} ===\n")
        log.flush()
        result = subprocess.run(
            [sys.executable, "-m", "babyactionlm.train_v2", str(config_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
        log.write(f"=== {time.strftime(LOG_TIME_FORMAT)} exit {result.returncode} ===\n")
    return result.returncode


def train_grid(config_paths: Sequence[Path], train_one: TrainOne = train_in_subprocess) -> dict[str, str]:
    """Train each config in order; return {run_name: "done" | "skipped" | "failed"}.

    Every config is validated first, so a typo fails the grid before hours of training.
    A run is skipped once it has ``selection.json``; its log goes to ``<run_dir>/train.log``.
    """
    jobs = []
    for path in config_paths:
        try:
            config = load_run_config(path)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        jobs.append((config.run_name, (Path(path), config.run_dir)))

    def make_run_dir(job: tuple[Path, Path]) -> None:
        """Make the run dir before the run starts (its log goes there)."""
        job[1].mkdir(parents=True, exist_ok=True)

    def train(job: tuple[Path, Path]) -> int:
        """Train the config into its run dir."""
        path, run_dir = job
        return train_one(path, run_dir / "train.log")

    return run_grid(jobs, train, lambda job: is_complete(job[1]), action="train", tag="grid", prepare=make_run_dir)


def main() -> None:
    """Run the grid from the command line; exit 1 if any run failed."""
    parser = argparse.ArgumentParser(description="Train a list of v2 configs sequentially (resumable).")
    parser.add_argument("configs", nargs="+", type=Path)
    args = parser.parse_args()
    statuses = train_grid(args.configs)
    for name, status in statuses.items():
        print(f"{status:8s} {name}")
    sys.exit(1 if "failed" in statuses.values() else 0)


if __name__ == "__main__":
    main()
