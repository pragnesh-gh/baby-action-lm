"""RoPE probe: the target-token loss by absolute position for one checkpoint.

Ticket 13. The old base models have 128-token pretraining windows. They run at 512 tokens with linear RoPE x4.
The probe checks that a fine-tuned old model still predicts well after position 128.
It runs teacher-forced forward passes over a split (validation by default). Like evaluate_v2, it excludes
over-length rows. By default it uses only the eval_limit rows of the run.
It reports the mean cross-entropy of the target tokens in 128-token position buckets
(0-127, 128-255, ... up to the max_length of the run). A position is the index of the
predicted token in the prompt + target sequence.

Caution: later buckets hold different content (second and third calls, long argument values),
so the buckets are not a controlled comparison. The check is "no blow-up after 128", not "equal loss".

Usage (repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python scripts/rope_probe.py runs/smoke/<run> [runs/smoke/<run> ...] --ckpt best --out results/rope_probe/probe.csv
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from babyactionlm.files import write_csv

BUCKET = 128


def loss_by_position(model, features: list[dict], pad_token_id: int, window: int, batch_size: int = 32) -> list[dict]:
    """Return one row per 128-token bucket of the window: the scored tokens and their mean target loss.

    The logits at index i predict the token at index i + 1, so that token has position i + 1.
    """
    import torch

    from babyactionlm.train import DynamicPaddingCollator

    collate = DynamicPaddingCollator(pad_token_id)
    n_buckets = window // BUCKET
    loss_sum = torch.zeros(n_buckets, dtype=torch.float64)
    count = torch.zeros(n_buckets, dtype=torch.long)
    device = next(model.parameters()).device
    for start in range(0, len(features), batch_size):
        batch = {k: v.to(device) for k, v in collate(features[start : start + batch_size]).items()}
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        labels = batch["labels"][:, 1:]
        token_loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().transpose(1, 2), labels, ignore_index=-100, reduction="none"
        )
        positions = torch.arange(1, labels.shape[1] + 1, device=device).expand_as(labels)
        scored = labels != -100
        bucket = (positions[scored] // BUCKET).cpu()
        loss_sum.index_add_(0, bucket, token_loss[scored].double().cpu())
        count.index_add_(0, bucket, torch.ones_like(bucket))
    return [
        {
            "positions": f"{b * BUCKET}-{(b + 1) * BUCKET - 1}",
            "tokens": int(count[b]),
            "mean_loss": float(loss_sum[b] / count[b]) if count[b] else float("nan"),
        }
        for b in range(n_buckets)
    ]


def probe_run(run_dir: str, ckpt: str, split: str, limit: int | None) -> list[dict]:
    """Load one checkpoint as evaluate_v2 does and the rows the run uses for ``split``, then probe it.

    The rows come from ``rows_for_run``, so ``limit`` (or the ``eval_limit`` of the run) keeps a
    seeded sample across all tools. The ``--limit`` of evaluate_v2 takes the first rows instead.
    Without ``limit``, a smoke run gives its eval_limit rows and other runs give the full split.
    """
    import torch
    from transformers import AutoTokenizer

    from babyactionlm.data import rows_for_run
    from babyactionlm.evaluate_v2 import load_model, load_run
    from babyactionlm.formatting import format_example
    from babyactionlm.train import encode_examples

    spec = load_run(run_dir, ckpt)
    tokenizer = AutoTokenizer.from_pretrained(spec.config.tokenizer_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(spec).to(device).eval()

    config = spec.config if limit is None else replace(spec.config, eval_limit=limit)
    kept = rows_for_run(config, split).rows
    examples = [format_example(r, spec.config.target_format, spec.config.include_tool_list) for r in kept]
    features = encode_examples(examples, tokenizer, spec.config.max_length)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows = loss_by_position(model, features, pad, spec.config.max_length)
    for row in rows:
        row.update(run=spec.name, checkpoint=spec.checkpoint_name, split=split, rows=len(kept))
    return rows


def main() -> None:
    """Probe each run and write one CSV (and print it)."""
    parser = argparse.ArgumentParser(description="Target-token loss by position bucket (ticket 13).")
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--ckpt", default="best", help="best, last or epoch_NN")
    parser.add_argument("--split", default="validation", choices=("validation", "eval"))
    parser.add_argument("--limit", type=int, default=None, help="rows to probe (default: the run's eval_limit)")
    parser.add_argument("--out", required=True, type=Path, help="CSV path")
    args = parser.parse_args()

    rows = [row for run_dir in args.run_dirs for row in probe_run(run_dir, args.ckpt, args.split, args.limit)]
    write_csv(args.out, rows, ["run", "checkpoint", "split", "rows", "positions", "tokens", "mean_loss"])
    for row in rows:
        print(f"{row['run']:<34} {row['positions']:>8}  tokens {row['tokens']:>6}  loss {row['mean_loss']:.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
