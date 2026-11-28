"""Fine-tune a small language model on Mobile Actions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from babyactionlm.config import load_yaml
from babyactionlm.data import load_mobile_actions, split_from_config, split_records
from babyactionlm.formatting import FormattedExample, format_example


class ExampleTooLong(ValueError):
    """A prompt + target + EOS does not fit the context window. The code never truncates an example."""


def _encode(prompt: str, target: str, tokenizer: Any) -> tuple[list[int], list[int]]:
    """Return (prompt ids, target ids + EOS id), without special tokens.

    The EOS id is appended directly; the text ``" </s>"`` is never tokenized,
    since a byte-level tokenizer would turn the space into a stray token.
    """
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    target_ids = list(tokenizer(target, add_special_tokens=False)["input_ids"]) + [tokenizer.eos_token_id]
    return prompt_ids, target_ids


def _require_fits(length: int, max_length: int) -> None:
    """Raise ExampleTooLong if an example of this length does not fit max_length."""
    if length > max_length:
        raise ExampleTooLong(f"example is {length} tokens: {length} > {max_length}")


def token_length(prompt: str, target: str, tokenizer: Any) -> int:
    """Return an example's token length: prompt + target + EOS."""
    prompt_ids, target_ids = _encode(prompt, target, tokenizer)
    return len(prompt_ids) + len(target_ids)


def check_fits(prompt: str, target: str, tokenizer: Any, max_length: int = 512) -> int:
    """Return the example's token length (prompt + target + EOS); raise ExampleTooLong if it exceeds max_length."""
    length = token_length(prompt, target, tokenizer)
    _require_fits(length, max_length)
    return length


def build_causal_lm_features(prompt: str, target: str, tokenizer: Any, max_length: int = 512) -> dict[str, list[int]]:
    """Tokenize a prompt and target into unpadded inputs and labels for training.

    The loss covers the target and EOS only: prompt labels are -100. Nothing is
    truncated; an example longer than max_length raises ExampleTooLong. Padding is done
    per batch by DynamicPaddingCollator.
    """
    prompt_ids, target_ids = _encode(prompt, target, tokenizer)
    _require_fits(len(prompt_ids) + len(target_ids), max_length)
    return {
        "input_ids": prompt_ids + target_ids,
        "labels": [-100] * len(prompt_ids) + target_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(target_ids)),
    }


class DynamicPaddingCollator:
    """Right-pad a batch to its longest example: pad id for inputs, -100 for labels, 0 for the mask."""

    def __init__(self, pad_token_id: int):
        """Remember the tokenizer's pad id."""
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        """Pad every feature list to the batch's longest example and stack them as tensors."""
        import torch

        width = max(len(feature["input_ids"]) for feature in features)
        fill = {"input_ids": self.pad_token_id, "labels": -100, "attention_mask": 0}
        return {
            key: torch.tensor(
                [list(feature[key]) + [value] * (width - len(feature[key])) for feature in features],
                dtype=torch.long,
            )
            for key, value in fill.items()
        }


def _limit(items: list[Any], limit: int | None) -> list[Any]:
    """Return the first limit items, or all items if no limit is set."""
    return items[:limit] if limit else items


def encode_examples(
    examples: list[FormattedExample],
    tokenizer: Any,
    max_length: int,
) -> list[dict[str, list[int]]]:
    """Tokenize examples for training. An over-length example raises; nothing is dropped silently.

    Remove over-length rows first with the preflight exclusion list.
    """
    return [build_causal_lm_features(example.prompt, example.target, tokenizer, max_length) for example in examples]


def precision_flags() -> dict[str, bool]:
    """Choose bf16 or fp16 training based on the available GPU."""
    import torch

    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    return {"bf16": bool(torch.cuda.is_bf16_supported()), "fp16": not bool(torch.cuda.is_bf16_supported())}


def _training_args(output_dir: str, config: dict[str, Any]):
    """Build the Hugging Face TrainingArguments from the config."""
    from transformers import TrainingArguments

    kwargs = {
        "output_dir": output_dir,
        "num_train_epochs": config.get("num_train_epochs", 3),
        "per_device_train_batch_size": config.get("per_device_train_batch_size", 4),
        "per_device_eval_batch_size": config.get("per_device_eval_batch_size", 4),
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps", 8),
        "learning_rate": config.get("learning_rate", 5e-5),
        "logging_steps": config.get("logging_steps", 10),
        "save_strategy": config.get("save_strategy", "epoch"),
        "eval_strategy": config.get("eval_strategy", "epoch"),
        "save_total_limit": config.get("save_total_limit", 2),
        "report_to": [],
        "seed": int(config.get("train_seed", 42)),
        **precision_flags(),
    }
    try:
        return TrainingArguments(**kwargs)
    except TypeError:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        return TrainingArguments(**kwargs)


def train_from_config(config_path: str | Path) -> None:
    """Fine-tune a model as described by a config file and save it."""
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer

    config = load_yaml(config_path)
    max_length = int(config.get("max_length", 128))
    target_format = str(config.get("target_format", "json_v1"))
    tokenizer = AutoTokenizer.from_pretrained(config["base_model_dir"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config["base_model_dir"])

    records = load_mobile_actions()
    if config.get("validation_source"):
        train_records, eval_records = split_from_config(records, config, "validation_source")
    else:
        train_records, eval_records = split_records(records)
    if config.get("exclusions_path"):
        # I import preflight here, not at the top: preflight imports this module.
        from babyactionlm.preflight import load_exclusions

        excluded = load_exclusions(config["exclusions_path"], include_tool_list=bool(config.get("include_tool_list")))
        before = (len(train_records), len(eval_records))
        train_records = [record for record in train_records if record.id not in excluded]
        eval_records = [record for record in eval_records if record.id not in excluded]
        print(f"excluded over-length rows: train {before[0] - len(train_records)}, validation {before[1] - len(eval_records)}")
    train_examples = [
        format_example(record, target_format=target_format)
        for record in _limit(train_records, config.get("train_limit"))
    ]
    eval_examples = [
        format_example(record, target_format=target_format)
        for record in _limit(eval_records, config.get("eval_limit"))
    ]
    train_dataset = Dataset.from_list(encode_examples(train_examples, tokenizer, max_length))
    eval_dataset = Dataset.from_list(encode_examples(eval_examples, tokenizer, max_length))

    trainer = Trainer(
        model=model,
        args=_training_args(config["output_dir"], config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DynamicPaddingCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])


def main() -> None:
    """Run training from the command line."""
    parser = argparse.ArgumentParser(description="Fine-tune BabyA/B on Mobile Actions.")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    train_from_config(args.config)


if __name__ == "__main__":
    main()
