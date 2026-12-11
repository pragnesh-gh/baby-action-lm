"""The v2 run-dir contract.

Ticket 06. One fine-tuning run lives in ``<runs_root>/<run_name>/``::

    config.yaml        the full RunConfig, defaults filled in (eval reads format, tokenizer,
                       RoPE scaling and the tool-list flag from here)
    checkpoints/epoch_01 ... epoch_25/   weights only, one per epoch
    selection.json     {"best": "epoch_07", "last": "epoch_25", "best_val_loss": ...}
    environment.json   pip freeze, versions, git hash, dataset revision, GPU
    train.log          stdout/stderr of the run (written by train_grid)
    train_subset_ids.json   low-data runs only: the fixed train subset's row ids
    eval.log           stdout/stderr of the best/last evals (written by eval_grid)

A run is complete once ``selection.json`` exists.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from babyactionlm.config import load_yaml
from babyactionlm.target_formats import TARGET_FORMATS

REQUIRED_KEYS = ("run_name", "base_model_dir", "target_format", "train_seed", "learning_rate")


@dataclass(frozen=True)
class RunConfig:
    """One v2 fine-tuning run. The defaults are the fixed training protocol.

    ``tokenizer_dir`` defaults to ``base_model_dir``. ``rope_scaling`` is a Hugging Face dict, such
    as ``{"type": "linear", "factor": 4.0}``. ``train_limit`` and ``eval_limit`` are for smoke runs:
    ``data.rows_for_run`` keeps a seeded sample (``split_seed``) of the train rows, and of the
    validation and eval rows. ``train_subset`` (such as ``{"n": 1000, "seed": 42}``) sets the fixed
    train subset of a low-data run.
    """

    run_name: str
    base_model_dir: str
    target_format: str
    train_seed: int
    learning_rate: float
    tokenizer_dir: str | None = None
    runs_root: str = "runs"
    rope_scaling: dict[str, Any] | None = None
    include_tool_list: bool = False
    split_seed: int = 42
    validation_source: str = "validation"
    validation_size: float = 0.1
    max_length: int = 512
    num_train_epochs: int = 25
    batch_size: int = 32
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "linear"
    max_grad_norm: float = 1.0
    exclusions_path: str | None = None
    train_limit: int | None = None
    eval_limit: int | None = None
    train_subset: dict[str, int] | None = None
    logging_steps: int = 10

    def __post_init__(self) -> None:
        """Fill the tokenizer default and validate values."""
        if self.tokenizer_dir is None:
            object.__setattr__(self, "tokenizer_dir", self.base_model_dir)
        if self.learning_rate is None:
            raise ValueError(f"{self.run_name}: learning_rate is not set (fill it in after the LR sweep, ticket 12)")
        if self.target_format not in TARGET_FORMATS:
            raise ValueError(
                f"{self.run_name}: target_format {self.target_format!r} is not a v2 format; expected one of {sorted(TARGET_FORMATS)}"
            )
        if self.train_subset is not None:
            subset = self.train_subset
            if not (isinstance(subset, dict) and set(subset) == {"n", "seed"} and isinstance(subset["n"], int) and subset["n"] > 0 and isinstance(subset["seed"], int)):
                raise ValueError(f"{self.run_name}: train_subset must be {{n: <positive int>, seed: <int>}}, not {subset!r}")
            if self.train_limit is not None:
                raise ValueError(f"{self.run_name}: train_subset and train_limit cannot both be set")

    @property
    def run_dir(self) -> Path:
        """The run's directory, ``<runs_root>/<run_name>``."""
        return Path(self.runs_root) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        """Return every field, defaults included, for writing ``config.yaml``."""
        return dataclasses.asdict(self)


_FIELDS = {field.name for field in dataclasses.fields(RunConfig)}


def load_run_config(path: str | Path) -> RunConfig:
    """Load and validate a v2 run config from YAML; unknown or missing required keys raise ValueError."""
    data = load_yaml(path)
    unknown = sorted(set(data) - _FIELDS)
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(unknown)}")
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"missing required config key(s): {', '.join(missing)}")
    return RunConfig(**data)


SELECTION_FILE = "selection.json"


def epoch_name(epoch: int) -> str:
    """Return a checkpoint directory name such as ``epoch_07``."""
    return f"epoch_{epoch:02d}"


def epoch_number(name: str) -> int:
    """Return the epoch of a checkpoint directory name: ``epoch_07`` -> 7 (inverse of ``epoch_name``)."""
    return int(name.removeprefix("epoch_"))


def best_epoch(val_loss_by_epoch: dict[int, float]) -> int:
    """Return the best epoch: lowest validation loss, earliest on ties.

    NaN/inf epochs are never best; a run with no finite loss (a diverged run) gets the last epoch.
    """
    epochs = sorted(val_loss_by_epoch)
    finite = [epoch for epoch in epochs if math.isfinite(val_loss_by_epoch[epoch])]
    return min(finite, key=lambda epoch: (val_loss_by_epoch[epoch], epoch)) if finite else epochs[-1]


def write_selection(run_dir: str | Path, val_loss_by_epoch: dict[int, float]) -> dict[str, Any]:
    """Write ``selection.json``: best = ``best_epoch``, last = final epoch.

    This file marks the run as complete, so the function writes it last and atomically.
    """
    if not val_loss_by_epoch:
        raise ValueError("no validation loss recorded; cannot select checkpoints")
    epochs = sorted(val_loss_by_epoch)
    last = epochs[-1]
    best = best_epoch(val_loss_by_epoch)
    selection = {
        "best": epoch_name(best),
        "last": epoch_name(last),
        "best_val_loss": val_loss_by_epoch[best],
        "last_val_loss": val_loss_by_epoch[last],
        "val_loss_by_epoch": {epoch_name(epoch): val_loss_by_epoch[epoch] for epoch in epochs},
    }
    path = Path(run_dir) / SELECTION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    tmp.replace(path)
    return selection


def read_selection(run_dir: str | Path) -> dict[str, Any]:
    """Read a run's ``selection.json``."""
    return json.loads((Path(run_dir) / SELECTION_FILE).read_text(encoding="utf-8"))


def val_loss_by_epoch(log_history: list[dict[str, Any]]) -> dict[int, float]:
    """Return {epoch: validation loss} from a Hugging Face Trainer ``log_history``."""
    return {round(entry["epoch"]): float(entry["eval_loss"]) for entry in log_history if "eval_loss" in entry}


def is_complete(run_dir: str | Path) -> bool:
    """Return True if the run's ``selection.json`` exists, which marks the run as complete."""
    return (Path(run_dir) / SELECTION_FILE).exists()
