"""Count how much of each eval prompt the model sees with two truncation modes.

Ticket 01. The script tokenizes each eval prompt (both target formats) in two modes.
"old_keep_start" is the HF default of v1 evaluate.py: it keeps the start and cuts the end.
"new_keep_end" keeps the end, like train.py and evaluate.py. Then the script counts the rows that contain:

- the output cue ("json:"/"tool:") at the end,
- the "command:" header,
- the whole command text (compared after a round trip through the tokenizer).

The script loads only the tokenizer, not a model. All v1 and v1.5 checkpoints use the same tokenizer.

Usage (from the repo root, with PYTHONPATH=src and HF_HUB_OFFLINE=1):
    python scripts/check_eval_inputs.py [--tokenizer DIR] [--model-max-length 128]
        [--max-new-tokens 64] [--out results/eval_input_check.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from typing import Any

from babyactionlm.data import load_mobile_actions, select_eval_records
from babyactionlm.evaluate import input_visibility, tokenize_prompt_for_generation
from babyactionlm.files import write_csv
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
    """Return the model input of v1 evaluate.py: HF default truncation, which keeps the start."""
    ids = tokenizer(prompt, truncation=True, max_length=prompt_budget)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)


def count_visible_parts(tokenizer: Any, prompts: list[str], model_inputs: list[str]) -> dict[str, int]:
    """Count rows whose model input kept the output cue, the command header, and the whole command."""
    counts = {"cue_kept": 0, "command_header_kept": 0, "whole_command_kept": 0}
    for prompt, model_input in zip(prompts, model_inputs):
        visibility = input_visibility(tokenizer, prompt, model_input)
        counts["cue_kept"] += visibility.cue_kept
        counts["command_header_kept"] += visibility.header_kept
        counts["whole_command_kept"] += visibility.command_visible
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
        new_inputs = [
            tokenize_prompt_for_generation(
                tokenizer, p, model_max_length=args.model_max_length, max_new_tokens=args.max_new_tokens
            )
            for p in prompts
        ]
        totals = [inputs.prompt_tokens_total for inputs in new_inputs]
        model_inputs_by_truncation = {
            "old_keep_start": [old_model_input(tokenizer, p, budget) for p in prompts],
            "new_keep_end": [tokenizer.decode(inputs.input_ids, skip_special_tokens=True) for inputs in new_inputs],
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
                    **count_visible_parts(tokenizer, prompts, model_inputs),
                }
            )
            print(f"[{target_format}] example model input, {truncation}: {model_inputs[0]!r}")

    write_csv(args.out, rows, COLUMNS)
    for row in rows:
        print(row)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
