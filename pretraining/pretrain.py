"""Pretrain a small LLaMA from scratch with a 512-token window.

Ticket 10. The code follows the cells of `ModelA-llama-from-scratch.ipynb` in order.
It differs from the notebook only in these points:

- It loads the v2 byte-level tokenizer (ticket 09) and does not train a tokenizer.
  It has no generation demo.
- `context_length` and `max_position_embeddings` are 512 (the notebook: 128).
- Micro-batch 8 x accumulation 4 = 32 blocks of 512 = 16k tokens per optimizer step.
  This is the same as the 16 x 8 blocks of 128 in the notebook.
- It trains in fp32 with matmul precision "highest" (no TF32). The notebook uses bf16 or fp16 on CUDA.
- It holds out about 1% of the paragraphs for validation and reports the validation loss and
  perplexity after each epoch. The notebook validates on the training corpus.
- It saves snapshots at epochs 5/10/15/20/25. The base model is the final epoch.
- It writes a provenance file: corpus and tokenizer hashes, config, environment, and the
  notebook settings (``ORIGINAL_NOTEBOOK``).
- Each paragraph ends in a newline, and the end-of-text token separates the documents (``training_text``).
- It trims the packed training blocks to whole optimizer steps (``whole_step_blocks``).

Run from the repo root (the script uses the GPU when one is available):

    PYTHONPATH=src python pretraining/pretrain.py \
        --corpus outputs/corpora/A_pretrain.txt --output-dir outputs/models/pretrain_v2/newA

``--random-init`` saves the same architecture and tokenizer without training, initialised with
``--seed``. Fine-tune seed k uses random-init seed k, so the spread across seeds includes the
luck of the init:

    PYTHONPATH=src python pretraining/pretrain.py --random-init --seed 1 \
        --output-dir outputs/models/pretrain_v2/random-init-s1
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from babyactionlm.files import sha256_file  # noqa: E402
from babyactionlm.run_dir import epoch_name  # noqa: E402
from babyactionlm.tokenizer_v2 import DOC_TOKEN, EOS_TOKEN, PAD_TOKEN  # noqa: E402
from babyactionlm.train_v2 import capture_environment  # noqa: E402

context_length = 512
DEFAULT_TOKENIZER_DIR = REPO / "outputs" / "tokenizer" / "bytebpe8k"
MATMUL_PRECISION = "highest"

ORIGINAL_NOTEBOOK = {
    "source": "pretraining/ModelA-llama-from-scratch.ipynb, ModelB-llama-from-scratch.ipynb",
    "context_length": 128,
    "max_position_embeddings": 128,
    "per_device_train_batch_size": 16,
    "gradient_accumulation_steps": 8,
    "tokens_per_optimizer_step": 16 * 8 * 128,
    "num_train_epochs": 25,
    "learning_rate": 3e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 200,
    "optimizer": "Trainer default (adamw_torch, weight_decay 0.0)",
    "precision": "bf16 if supported else fp16 on CUDA; matmul precision 'high'",
    "gradient_checkpointing": True,
    "seed": 42,
    "validation": "the training corpus itself",
}


def is_paragraph(line):
    """Return True for a ``load_dataset("text")`` row that holds text: not empty and not a ``<|doc|>`` marker."""
    return bool(line.strip()) and not line.startswith(DOC_TOKEN)


def training_text(row):
    """Return the text that one ``load_dataset("text")`` row adds to the packed stream.

    A paragraph keeps its line break. A document marker becomes the end-of-text token
    (the GPT-2-style document boundary). A blank row adds nothing. Without this, packing glues
    paragraphs together ("room.The"), the model never sees the newline of the fine-tuning
    prompts, and it learns the document file names as text.
    """
    if row.startswith(DOC_TOKEN):
        return EOS_TOKEN
    return row + "\n" if row.strip() else ""


def split_validation(lines, fraction=0.01, seed=42):
    """Hold out a seeded ``fraction`` of the paragraphs. All other lines stay in train, in order.

    Corpora A and B have only 3 and 20 documents, so the split is over paragraphs
    (``is_paragraph``), not documents.
    """
    candidates = [i for i, line in enumerate(lines) if is_paragraph(line)]
    n_val = round(len(candidates) * fraction)
    held_out = set(random.Random(seed).sample(candidates, n_val))
    train = [line for i, line in enumerate(lines) if i not in held_out]
    val = [lines[i] for i in sorted(held_out)]
    return train, val


def group_texts(examples):
    """Concatenate all input_ids and cut them into full blocks of context_length. Drop the remainder."""
    concatenated = sum(examples["input_ids"], [])
    total_len = (len(concatenated) // context_length) * context_length
    concatenated = concatenated[:total_len]
    result = {
        "input_ids": [concatenated[i:i+context_length] for i in range(0, total_len, context_length)]
    }
    return result


def build_config(tokenizer, max_ctx=context_length):
    """Return the LLaMA config of the notebook for this tokenizer.

    ``max_ctx`` must equal the block length of ``group_texts``. ``rope_theta`` is the LlamaConfig
    default. The word embeddings are untied, as in the old config.json.
    """
    return LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        bos_token_id=tokenizer.convert_tokens_to_ids(EOS_TOKEN),
        eos_token_id=tokenizer.convert_tokens_to_ids(EOS_TOKEN),
        pad_token_id=tokenizer.convert_tokens_to_ids(PAD_TOKEN),
        max_position_embeddings=max_ctx,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )


def whole_step_blocks(n_blocks, batch_size, grad_accum):
    """Return how many training blocks to keep, so that an epoch is a whole number of optimizer steps.

    transformers 4.51 counts ``max_steps`` as epochs x floor(batches / grad_accum), but it sizes the
    partial last step of an epoch from the sample count. With a partial step, runs (also resumed runs)
    do not stop at the end of their last epoch. The function keeps only the blocks of whole batches
    and whole steps. The dropped tail is less than one step, like the remainder that ``group_texts`` drops.
    """
    batches = n_blocks // batch_size
    steps = batches // grad_accum
    return steps * grad_accum * batch_size


def sha256_tokenizer(tokenizer_dir):
    """Hash every file of a saved tokenizer (vocab and merges, special tokens, config) together.

    For each ``*.json`` file in name order, the digest gets the file name, a NUL byte and the
    file's own sha256 hex digest. So a renamed or changed file changes the hash.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(tokenizer_dir).glob("*.json")):
        digest.update(path.name.encode("utf-8") + b"\0" + sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def tokenizer_record(tokenizer_dir, tokenizer):
    """Return the provenance entry of the tokenizer: its folder, its hashes and its vocabulary size."""
    return {
        "dir": str(tokenizer_dir),
        "sha256": sha256_file(Path(tokenizer_dir) / "tokenizer.json"),
        "all_files_sha256": sha256_tokenizer(tokenizer_dir),
        "vocab_size": len(tokenizer),
    }


def pretraining_environment():
    """Return the fine-tuning environment record without its dataset fields. Pretraining reads no dataset."""
    return {k: v for k, v in capture_environment().items() if k not in ("dataset", "dataset_revision")}


def make_random_init(out_dir, seed, tokenizer_dir=DEFAULT_TOKENIZER_DIR):
    """Initialise the pretraining architecture with ``seed`` and save it, untrained, with its tokenizer.

    The function sets the seed before it builds the model, because the model constructor draws the weights.
    """
    out_dir, tokenizer_dir = Path(out_dir), Path(tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    config = build_config(tokenizer)
    set_seed(seed)
    model = LlamaForCausalLM(config)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    provenance = {
        "script": {"path": "pretraining/pretrain.py", "sha256": sha256_file(Path(__file__))},
        "seed": seed,
        "trained": False,
        "tokenizer": tokenizer_record(tokenizer_dir, tokenizer),
        "model_config": config.to_dict(),
        "num_parameters": model.num_parameters(),
        "environment": pretraining_environment(),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def check_resumable(trainer_dir, run_args):
    """Return True if ``trainer_dir`` holds checkpoints of a run with the same settings.

    Raises ValueError if it holds checkpoints of a run with different settings (e.g. a smoke run).
    Without this check, the run silently takes their scheduler and step count.
    """
    trainer_dir = Path(trainer_dir)
    signature_file = trainer_dir / "run_args.json"
    if not any(trainer_dir.glob("checkpoint-*")):
        trainer_dir.mkdir(parents=True, exist_ok=True)
        signature_file.write_text(json.dumps(run_args, indent=2, sort_keys=True), encoding="utf-8")
        return False
    previous = json.loads(signature_file.read_text(encoding="utf-8")) if signature_file.exists() else None
    if previous != run_args:
        raise ValueError(
            f"{trainer_dir} holds checkpoints of a run with different settings; "
            f"use a new --output-dir or delete it. previous={previous} now={run_args}"
        )
    return True


def validation_rows(log_history):
    """Return one row per evaluation: epoch, validation loss and perplexity.

    The epoch is fractional only at the end of a --max-steps run.
    """
    return [
        {
            "epoch": round(entry["epoch"], 2),
            "step": entry["step"],
            "eval_loss": entry["eval_loss"],
            "perplexity": math.exp(entry["eval_loss"]),
        }
        for entry in log_history
        if "eval_loss" in entry
    ]


class EpochArtifacts(TrainerCallback):
    """After the evaluation of each epoch, write logs/validation.csv and save the requested snapshots.

    It saves a snapshot only at a whole epoch.
    """

    def __init__(self, model_path, tokenizer, snapshot_epochs):
        self.model_path = Path(model_path)
        self.tokenizer = tokenizer
        self.snapshot_epochs = set(snapshot_epochs)

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        pd.DataFrame(validation_rows(state.log_history)).to_csv(self.model_path / "logs" / "validation.csv", index=False)
        epoch = round(state.epoch)
        whole_epoch = abs(state.epoch - epoch) < 1e-6
        if whole_epoch and epoch in self.snapshot_epochs and model is not None:
            snapshot = self.model_path / "snapshots" / epoch_name(epoch)
            model.save_pretrained(snapshot)
            self.tokenizer.save_pretrained(snapshot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", help="pretraining text, e.g. outputs/corpora/A_pretrain.txt")
    parser.add_argument("--output-dir", required=True,
                        help="run directory (final/, snapshots/, logs/, provenance.json); with --random-init, the model")
    parser.add_argument("--tokenizer-dir", default=str(DEFAULT_TOKENIZER_DIR))
    parser.add_argument("--epochs", type=float, default=25)
    parser.add_argument("--max-steps", type=int, default=-1, help="cap optimizer steps (smoke runs); -1 = use epochs")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--seed", type=int,
                        help="weight-init and data-order seed (default 42, as in the notebook; required with --random-init)")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--snapshot-epochs", default="5,10,15,20,25")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    parser.add_argument("--random-init", action="store_true",
                        help="save the untrained model for --seed into --output-dir; no corpus, no training (G11-2)")
    args = parser.parse_args(argv)
    if args.corpus is None and not args.random_init:
        parser.error("--corpus is required unless --random-init is given")
    if args.seed is None:
        if args.random_init:
            parser.error("--seed is required with --random-init")
        args.seed = 42
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.random_init:
        provenance = make_random_init(args.output_dir, args.seed, args.tokenizer_dir)
        print(f"saved {args.output_dir}")
        return provenance
    started = time.time()

    corpus = Path(args.corpus)
    model_path = Path(args.output_dir)
    tokenizer_dir = Path(args.tokenizer_dir)
    data_dir = model_path / "data"

    for sub in ("logs", "final", "data", "snapshots"):
        os.makedirs(model_path / sub, exist_ok=True)

    lines = corpus.read_text(encoding="utf-8").splitlines()
    train_lines, val_lines = split_validation(lines, fraction=args.val_fraction, seed=args.split_seed)
    training_files = [str(data_dir / "train.txt")]
    eval_files = [str(data_dir / "validation.txt")]
    Path(training_files[0]).write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    Path(eval_files[0]).write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    # I do not set pad = eos: the collator masks pad labels, and the blocks use eos between documents.
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    raw_datasets = load_dataset(
        "text",
        data_files={
            "train": training_files,
            "validation": eval_files
        }
    )

    def tokenize_function(examples):
        texts = [training_text(row) for row in examples["text"]]
        return tokenizer(texts, return_attention_mask=False, return_token_type_ids=False,)

    tokenized = raw_datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=raw_datasets["train"].column_names
    )
    tokenized_datasets = tokenized.map(group_texts, batched=True)
    packed_train_blocks = len(tokenized_datasets["train"])
    keep = whole_step_blocks(packed_train_blocks, args.batch_size, args.grad_accum)
    tokenized_datasets["train"] = tokenized_datasets["train"].select(range(keep))
    for split in ("train", "validation"):
        if len(tokenized_datasets[split]) == 0:
            raise ValueError(f"the {split} split has no full {context_length}-token block; use a larger corpus or fraction")
    print(tokenized_datasets)

    config = build_config(tokenizer, max_ctx=context_length)
    set_seed(args.seed)
    model = LlamaForCausalLM(config)
    model.gradient_checkpointing_enable()

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    use_cuda = torch.cuda.is_available() and not args.cpu
    torch.set_float32_matmul_precision(MATMUL_PRECISION)

    snapshot_epochs = [int(e) for e in args.snapshot_epochs.split(",") if e.strip()]
    training_args = TrainingArguments(
        output_dir=str(model_path / "trainer"),
        overwrite_output_dir=True,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="epoch",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        gradient_accumulation_steps=args.grad_accum,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        learning_rate=args.learning_rate,
        logging_steps=10,
        fp16=False,
        bf16=False,
        metric_for_best_model="eval_loss",
        use_cpu=not use_cuda,
        seed=args.seed,
        report_to=["none"],
    )

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        callbacks=[EpochArtifacts(model_path, tokenizer, snapshot_epochs)],
    )

    run_args = {k: v for k, v in vars(args).items() if k not in ("output_dir", "random_init")}
    resumed = check_resumable(model_path / "trainer", run_args)
    trainer.train(resume_from_checkpoint=True if resumed else None)

    pd.DataFrame(trainer.state.log_history).to_csv(model_path / "logs" / "losses.csv", index=False)
    trainer.save_model(str(model_path / "final"))
    tokenizer.save_pretrained(str(model_path / "final"))

    curve = validation_rows(trainer.state.log_history)
    provenance = {
        "script": {"path": "pretraining/pretrain.py", "sha256": sha256_file(Path(__file__))},
        "args": run_args,
        "corpus": {"path": str(corpus), "bytes": corpus.stat().st_size, "sha256": sha256_file(corpus)},
        "tokenizer": tokenizer_record(tokenizer_dir, tokenizer),
        "split": {
            "seed": args.split_seed,
            "fraction": args.val_fraction,
            "train_paragraphs": sum(1 for line in train_lines if is_paragraph(line)),
            "validation_paragraphs": len(val_lines),
        },
        "data": {
            "train_sha256": sha256_file(training_files[0]),
            "validation_sha256": sha256_file(eval_files[0]),
            "packed_train_blocks": packed_train_blocks,
            "train_blocks": len(tokenized_datasets["train"]),
            "validation_blocks": len(tokenized_datasets["validation"]),
            "context_length": context_length,
        },
        "model_config": config.to_dict(),
        "num_parameters": model.num_parameters(),
        "training": {
            "num_train_epochs": args.epochs,
            "max_steps": args.max_steps,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "tokens_per_optimizer_step": args.batch_size * args.grad_accum * context_length,
            "learning_rate": args.learning_rate,
            "lr_scheduler_type": training_args.lr_scheduler_type.value,
            "warmup_steps": args.warmup_steps,
            "optimizer": str(training_args.optim.value),
            "weight_decay": training_args.weight_decay,
            "adam_betas": [training_args.adam_beta1, training_args.adam_beta2],
            "adam_epsilon": training_args.adam_epsilon,
            "max_grad_norm": training_args.max_grad_norm,
            "precision": "fp32",
            "matmul_precision": MATMUL_PRECISION,
            "gradient_checkpointing": True,
            "seed": args.seed,
            "device": "cuda" if use_cuda else "cpu",
            "optimizer_steps": trainer.state.global_step,
            "snapshot_epochs": snapshot_epochs,
            "resumed": resumed,
            "wall_clock_seconds": round(time.time() - started, 1),
        },
        "validation_curve": curve,
        "final_validation": curve[-1],
        "original_notebook": ORIGINAL_NOTEBOOK,
        "environment": pretraining_environment(),
    }
    (model_path / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print(f"model num parameters = {model.num_parameters()}")
    print("CUDA used:", use_cuda, "| precision: fp32")
    print("final validation:", curve[-1])
    return provenance


if __name__ == "__main__":
    main()
