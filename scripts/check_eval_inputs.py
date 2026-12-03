"""Count how much of each eval prompt the model sees, before vs after the ticket-01 fix.

For every eval prompt (both target formats) this script tokenizes the prompt the way the
OLD evaluate.py did (HF default: keep the start, cut the end) and the way the NEW one does
(keep the end, like train.py), then counts rows that still contain:

- the output cue ("json:"/"tool:") at the end,
- the "command:" header,
- the whole command (header and cue both present).

No model is loaded: only the tokenizer. All v1/v1.5 checkpoints share one tokenizer.

Usage (from the repo root, with PYTHONPATH=src and HF_HUB_OFFLINE=1):
    python scripts/check_eval_inputs.py [--tokenizer DIR] [--model-max-length 128]
        [--max-new-tokens 64] [--out results/eval_input_check.csv]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median
from typing import Any

from babyactionlm.data import load_mobile_actions, select_eval_records
from babyactionlm.evaluate import input_visibility, tokenize_prompt_for_generation
from babyactionlm.formatting import format_prompt

TARGET_FORMATS = ("json_v1", "dsl_v1")
COLUMNS = [
    "tokenizer",
    "target_format",
    "truncation",
    "prompt_budget",
    "n",
    "median_prompt_tokens",
    "cue_kept",
    "command_header_kept",
    "whole_command_kept",
]


def old_model_input(tokenizer: Any, prompt: str, prompt_budget: int) -> str:
    """What v1 evaluate.py fed the model: HF default truncation (keeps the START)."""
    ids = tokenizer(prompt, truncation=True, max_length=prompt_budget)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)


def new_model_input(tokenizer: Any, prompt: str, model_max_length: int, max_new_tokens: int) -> str:
    """What the fixed evaluate.py feeds the model (keeps the END)."""
    inputs = tokenize_prompt_for_generation(
        tokenizer, prompt, model_max_length=model_max_length, max_new_tokens=max_new_tokens
    )
    return tokenizer.decode(inputs.input_ids, skip_special_tokens=True)


def count_visible_parts(prompts: list[str], model_inputs: list[str]) -> dict[str, int]:
    """Count rows whose model input kept the cue, the command header, and both.

    Both kept means the whole command was seen: the kept tokens are one contiguous
    piece of the prompt, and the command sits between the header and the cue.
    """
    counts = {"cue_kept": 0, "command_header_kept": 0, "whole_command_kept": 0}
    for prompt, model_input in zip(prompts, model_inputs):
        visibility = input_visibility(prompt, model_input)
        counts["cue_kept"] += visibility.cue_kept
        counts["command_header_kept"] += visibility.command_visible
        counts["whole_command_kept"] += visibility.cue_kept and visibility.command_visible
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", default="outputs/models/v15/babyB-dsl-3")
    parser.add_argument("--model-max-length", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("results/eval_input_check.csv"))
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    budget = max(1, args.model_max_length - args.max_new_tokens)
    records = select_eval_records(load_mobile_actions())

    rows = []
    for target_format in TARGET_FORMATS:
        prompts = [format_prompt(record, target_format=target_format) for record in records]
        totals = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        model_inputs_by_truncation = {
            "old_keep_start": [old_model_input(tokenizer, p, budget) for p in prompts],
            "new_keep_end": [
                new_model_input(tokenizer, p, args.model_max_length, args.max_new_tokens) for p in prompts
            ],
        }
        for truncation, model_inputs in model_inputs_by_truncation.items():
            rows.append(
                {
                    "tokenizer": args.tokenizer,
                    "target_format": target_format,
                    "truncation": truncation,
                    "prompt_budget": budget,
                    "n": len(prompts),
                    "median_prompt_tokens": median(totals),
                    **count_visible_parts(prompts, model_inputs),
                }
            )
            print(f"[{target_format}] example model input, {truncation}: {model_inputs[0]!r}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
