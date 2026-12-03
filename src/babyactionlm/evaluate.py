"""Evaluate a fine-tuned model on Mobile Actions tool calls."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from babyactionlm.config import load_yaml
from babyactionlm.data import load_mobile_actions, select_eval_records, split_train_dev_records
from babyactionlm.formatting import COMMAND_HEADER, format_example
from babyactionlm.metrics import per_tool_summary, score_predictions
from babyactionlm.reporting import write_per_tool_csv, write_summary_csv
from babyactionlm.schema import from_dataset_function, parse_tool_call


@dataclass(frozen=True)
class PromptInputs:
    """The prompt token ids the model sees, plus how much of the prompt survived trimming."""

    input_ids: list[int]
    prompt_tokens_total: int
    prompt_tokens_kept: int
    command_visible: bool


@dataclass(frozen=True)
class InputVisibility:
    """Which key parts of a prompt survived into the decoded model input."""

    cue_kept: bool
    header_kept: bool
    command_visible: bool


def _normalize(text: str) -> str:
    """Lowercase and drop whitespace: the v1 tokenizer lowercases and loses newlines."""
    return "".join(text.lower().split())


def input_visibility(tokenizer: Any, prompt: str, model_input: str) -> InputVisibility:
    """Check which parts of the prompt survive in the decoded model input.

    The prompt ends with "<COMMAND_HEADER> <command>" and then the output cue ("JSON:"/"TOOL:")
    on its last line. The command counts as visible only if all of its text survives. It is
    compared after a round trip through the tokenizer, because the v1 tokenizer drops
    characters such as "+" and "@".
    """
    body, cue = prompt.strip().rsplit("\n", 1)
    command = body.rsplit(COMMAND_HEADER, 1)[-1]
    command_as_seen = tokenizer.decode(tokenizer(command, add_special_tokens=False)["input_ids"])
    seen = _normalize(model_input)
    return InputVisibility(
        cue_kept=seen.endswith(_normalize(cue)),
        header_kept=_normalize(COMMAND_HEADER) in seen,
        command_visible=_normalize(command_as_seen) in seen,
    )


def tokenize_prompt_for_generation(
    tokenizer: Any,
    prompt: str,
    *,
    model_max_length: int,
    max_new_tokens: int,
) -> PromptInputs:
    """Tokenize the prompt and keep its END so it fits the window with room for new tokens.

    This matches ``train.build_causal_lm_features``: no special tokens, and the prompt is
    trimmed from the left so the command and the output cue survive. (v1 truncated from the
    right and dropped them; see ticket 01.)
    """
    prompt_budget = max(1, model_max_length - max_new_tokens)
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    kept_ids = prompt_ids[-prompt_budget:]
    model_input = tokenizer.decode(kept_ids, skip_special_tokens=True)
    visibility = input_visibility(tokenizer, prompt, model_input)
    # A lost output cue means the trimming is broken, not that the data is long: fail loudly.
    # A partly cut command only means the command is long: keep the row and flag it.
    if not visibility.cue_kept:
        raise ValueError(
            f"output cue missing from the end of the model input after trimming "
            f"to {prompt_budget} tokens; model input was {model_input!r}"
        )
    return PromptInputs(
        input_ids=kept_ids,
        prompt_tokens_total=len(prompt_ids),
        prompt_tokens_kept=len(kept_ids),
        command_visible=visibility.command_visible,
    )


def generate_text(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int) -> tuple[str, PromptInputs]:
    """Generate the model's reply to a prompt using greedy decoding.

    Returns the reply and the trimmed prompt the model actually saw.
    """
    import torch

    model_max_length = int(getattr(model.config, "max_position_embeddings", 128))
    prompt_inputs = tokenize_prompt_for_generation(
        tokenizer,
        prompt,
        model_max_length=model_max_length,
        max_new_tokens=max_new_tokens,
    )
    input_ids = torch.tensor([prompt_inputs.input_ids], device=model.device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = outputs[0][input_ids.shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip(), prompt_inputs


def evaluate_from_config(config_path: str | Path) -> None:
    """Run the evaluation described by a config file and save the results."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = load_yaml(config_path)
    model_dir = config["model_dir"]
    target_format = str(config.get("target_format", "json_v1"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    model.eval()

    all_records = load_mobile_actions()
    if config.get("eval_source") == "dev":
        _, records = split_train_dev_records(
            all_records,
            dev_size=float(config.get("dev_size", 0.1)),
            seed=int(config.get("seed", 42)),
        )
    else:
        records = select_eval_records(all_records, cap=int(config.get("eval_cap", 1000)), seed=int(config.get("seed", 42)))
    if config.get("eval_limit"):
        records = records[: int(config["eval_limit"])]

    golds = []
    preds = []
    raw_rows = []
    for record in records:
        example = format_example(record, target_format=target_format)
        gold = from_dataset_function(record.messages[2]["tool_calls"][0]["function"])
        max_new_tokens = int(config.get("max_new_tokens", 64))
        text, prompt_inputs = generate_text(model, tokenizer, example.prompt, max_new_tokens)
        pred = parse_tool_call(text)
        golds.append(gold)
        preds.append(pred)
        raw_rows.append(
            {
                "id": record.id,
                "command": record.messages[1]["content"],
                "gold": gold.__dict__,
                "prediction": pred.__dict__,
                "raw_text": text,
                "prompt_tokens_total": prompt_inputs.prompt_tokens_total,
                "prompt_tokens_kept": prompt_inputs.prompt_tokens_kept,
                "command_visible": prompt_inputs.command_visible,
            }
        )

    timestamp = datetime.now().isoformat(timespec="seconds")
    summary = score_predictions(
        golds,
        preds,
        model=str(config.get("model_name", Path(model_dir).name)),
        checkpoint=model_dir,
        eval_set=str(config.get("eval_set", "eval")),
        timestamp=timestamp,
        config_path=str(config_path),
    )
    # Share of rows whose "Command:" header was trimmed away (scored anyway; ticket 01).
    summary["command_cut_rate"] = (
        sum(not row["command_visible"] for row in raw_rows) / len(raw_rows) if raw_rows else 0.0
    )
    raw_path = Path(config.get("raw_predictions_path", "outputs/predictions/eval_predictions.jsonl"))
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as handle:
        for row in raw_rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    write_summary_csv(config.get("summary_path", "results/summary.csv"), [summary])
    write_per_tool_csv(
        config.get("per_tool_path", "results/per_tool.csv"),
        per_tool_summary(golds, preds, model=str(summary["model"]), eval_set=str(summary["eval_set"])),
    )


def main() -> None:
    """Run the evaluation from the command line."""
    parser = argparse.ArgumentParser(description="Evaluate BabyActionLM checkpoints.")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    evaluate_from_config(args.config)


if __name__ == "__main__":
    main()
