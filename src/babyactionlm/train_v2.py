"""Fine-tune one v2 run under the fixed training protocol.

Ticket 06. AdamW (0.9/0.999, eps 1e-8), weight decay 0.01, clip 1.0, linear
decay after 5% warmup, batch 32 without accumulation, fp32, 25 epochs, validation loss every
epoch, no generation during training. Rows are reshuffled each epoch with ``train_seed``.

Checkpoints: weights only for every epoch in ``checkpoints/epoch_NN``. The full Trainer
state (optimizer, scheduler, RNG) stays for the latest epoch only, under ``trainer_state/``,
so a killed run resumes where it stopped. After it writes ``selection.json``, the run deletes
the trainer state.

Usage (repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python -m babyactionlm.train_v2 outputs/configs/v2/smoke/smoke-a.yaml
Normally run through ``babyactionlm.train_grid``.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from babyactionlm.data import DATASET_NAME, DATASET_REVISION, load_mobile_actions, rows_for_run, run_exclusions
from babyactionlm.formatting import format_example
from babyactionlm.run_dir import (
    RunConfig,
    epoch_name,
    is_complete,
    load_run_config,
    val_loss_by_epoch,
    write_selection,
)
from babyactionlm.train import DynamicPaddingCollator, encode_examples

CHECKPOINTS = "checkpoints"
TRAINER_STATE = "trainer_state"
TRAIN_SUBSET_IDS = "train_subset_ids.json"


def _git(*args: str) -> str:
    """Run a git command in this file's repo and return its output, or "" on failure."""
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=Path(__file__).resolve().parent
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def capture_environment() -> dict[str, Any]:
    """Return what a run needs to be reproduced: versions, pip freeze, git hash, dataset revision, GPU."""
    import datasets
    import torch
    import transformers

    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False)
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "dataset": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "pip_freeze": freeze.stdout.splitlines(),
    }


def _record_environment(run_dir: Path) -> None:
    """Append this session's environment to ``environment.json`` (one entry per start or resume)."""
    path = run_dir / "environment.json"
    sessions = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    sessions.append(capture_environment())
    path.write_text(json.dumps(sessions, indent=2), encoding="utf-8")


def _write_or_check_config(config: RunConfig) -> None:
    """Write ``config.yaml``; on resume, refuse if the config changed since the run started."""
    path = config.run_dir / "config.yaml"
    if path.exists():
        if load_run_config(path) != config:
            raise ValueError(f"{path} differs from the given config; delete the run dir to restart it")
        return
    path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")


def load_base_model(config: RunConfig):
    """Load the base model in fp32, applying RoPE scaling if the config asks for it."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    model_config = AutoConfig.from_pretrained(config.base_model_dir)
    if config.rope_scaling:
        model_config.rope_scaling = dict(config.rope_scaling)
        model_config.max_position_embeddings = config.max_length
    if model_config.max_position_embeddings < config.max_length:
        raise ValueError(
            f"{config.base_model_dir} has max_position_embeddings={model_config.max_position_embeddings} "
            f"< max_length={config.max_length}; set rope_scaling"
        )
    return AutoModelForCausalLM.from_pretrained(config.base_model_dir, config=model_config, torch_dtype=torch.float32)


def record_train_subset(rows: list, config: RunConfig) -> None:
    """Record the ids of a low-data run's fixed train subset; refuse a changed subset on resume.

    ``rows_for_run`` draws the subset (``train_subset: {n, seed}``), so every run with the same
    subset seed trains on the same rows whatever its train seed. The ids go to
    ``<run_dir>/train_subset_ids.json``. Without ``train_subset`` nothing is written.
    """
    if config.train_subset is None:
        return
    record = {**config.train_subset, "ids": [row.id for row in rows]}
    path = config.run_dir / TRAIN_SUBSET_IDS
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise ValueError(f"{path}: the train subset changed since the run started; delete the run dir to restart it")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")


def _datasets(config: RunConfig, tokenizer: Any):
    """Return (train, validation) HF Datasets: v2 prompt + target, over-length rows excluded."""
    from datasets import Dataset

    records, excluded = load_mobile_actions(), run_exclusions(config)
    train = rows_for_run(config, "train", records, excluded)
    validation = rows_for_run(config, "validation", records, excluded)
    if config.exclusions_path:
        print(f"excluded over-length rows: train {train.n_excluded}, validation {validation.n_excluded}")
    record_train_subset(train.rows, config)

    def encode(records):
        """Format and tokenize records into a Dataset."""
        examples = [
            format_example(record, target_format=config.target_format, include_tool_list=config.include_tool_list)
            for record in records
        ]
        return Dataset.from_list(encode_examples(examples, tokenizer, config.max_length))

    print(f"rows: train {len(train.rows)}, validation {len(validation.rows)}")
    return encode(train.rows), encode(validation.rows)


def _training_args(config: RunConfig):
    """Return the TrainingArguments of the training protocol."""
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(config.run_dir / TRAINER_STATE),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=config.max_grad_norm,
        optim="adamw_torch",
        fp16=False,
        bf16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=config.logging_steps,
        seed=config.train_seed,
        data_seed=config.train_seed,
        report_to=[],
        dataloader_num_workers=0,
    )


def _epoch_weights_callback(checkpoints_dir: Path):
    """A TrainerCallback that saves weights only to ``checkpoints/epoch_NN`` after each epoch's save."""
    from transformers import TrainerCallback

    class EpochWeights(TrainerCallback):
        def on_save(self, args, state, control, model=None, **kwargs):
            """Save the weights after the Trainer saves (and rotates) its own checkpoint for this epoch."""
            target = checkpoints_dir / epoch_name(round(state.epoch))
            model.save_pretrained(target, safe_serialization=True)
            print(f"saved {target}", flush=True)

    return EpochWeights()


def _v2_trainer_class():
    """The Hugging Face Trainer with two fixes for this protocol.

    1. Weight decay skips every norm weight. Transformers 4.51 matches norms by the
       names ``layernorm``/``rmsnorm``, so Llama's final ``model.norm.weight`` would be decayed.
    2. Resuming works on torch 2.1. Transformers 4.51 reloads ``rng_state.pth`` with
       ``torch.load(weights_only=True)``, which torch 2.1 rejects because the file holds numpy
       RNG state. The file is the Trainer's own output from this run, so that one call uses
       ``weights_only=False``.
    """
    import torch
    from transformers import Trainer

    class V2Trainer(Trainer):
        def get_decay_parameter_names(self, model):
            """Biases and every parameter whose name contains ``norm`` get no weight decay."""
            return [name for name in super().get_decay_parameter_names(model) if "norm" not in name]

        def _load_rng_state(self, checkpoint):
            """Reload the RNG state with ``weights_only=False`` (see the class docstring)."""
            original = torch.load

            def load(*args, **kwargs):
                """torch.load with weights_only forced off."""
                kwargs["weights_only"] = False
                return original(*args, **kwargs)

            torch.load = load
            try:
                super()._load_rng_state(checkpoint)
            finally:
                torch.load = original

    return V2Trainer


def _backfill_epoch_weights(trainer_checkpoint: Path, checkpoints_dir: Path) -> None:
    """If a kill landed between the Trainer save and the epoch-weights save, copy the weights over."""
    state = json.loads((trainer_checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    target = checkpoints_dir / epoch_name(round(state["epoch"]))
    if target.is_dir():
        return
    target.mkdir(parents=True)
    for name in ("config.json", "generation_config.json", "model.safetensors"):
        if (trainer_checkpoint / name).exists():
            shutil.copy2(trainer_checkpoint / name, target / name)
    print(f"backfilled {target} from {trainer_checkpoint}", flush=True)


def train_run(config_path: str | Path) -> dict[str, Any]:
    """Train (or resume) one run and write its ``selection.json``; return the selection."""
    from transformers import AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint

    config = load_run_config(config_path)
    run_dir = config.run_dir
    if is_complete(run_dir):
        raise ValueError(f"{run_dir} is already complete")
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_or_check_config(config)
    _record_environment(run_dir)

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_base_model(config)
    train_dataset, validation_dataset = _datasets(config, tokenizer)

    state_dir = run_dir / TRAINER_STATE
    resume_from = get_last_checkpoint(str(state_dir)) if state_dir.is_dir() else None
    print(f"resume from: {resume_from}" if resume_from else "fresh start", flush=True)
    if resume_from:
        _backfill_epoch_weights(Path(resume_from), run_dir / CHECKPOINTS)
    trainer = _v2_trainer_class()(
        model=model,
        args=_training_args(config),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DynamicPaddingCollator(tokenizer.pad_token_id),
        callbacks=[_epoch_weights_callback(run_dir / CHECKPOINTS)],
    )
    trainer.train(resume_from_checkpoint=resume_from)

    history = val_loss_by_epoch(trainer.state.log_history)
    missing = [epoch for epoch in range(1, config.num_train_epochs + 1) if not (run_dir / CHECKPOINTS / epoch_name(epoch)).is_dir()]
    if missing or sorted(history) != list(range(1, config.num_train_epochs + 1)):
        raise RuntimeError(f"incomplete run: missing epoch checkpoints {missing}, val-loss epochs {sorted(history)}")
    selection = write_selection(run_dir, history)
    shutil.rmtree(state_dir)
    print(f"selection: best {selection['best']} ({selection['best_val_loss']:.4f}), last {selection['last']}")
    return selection


def main() -> None:
    """Train one run from the command line."""
    parser = argparse.ArgumentParser(description="Fine-tune one BabyActionLM v2 run (resumable).")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    train_run(args.config)


if __name__ == "__main__":
    main()
