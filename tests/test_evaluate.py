import pytest

from babyactionlm.data import MobileActionRecord
from babyactionlm.evaluate import PromptInputs, prediction_row, tokenize_prompt_for_generation


class WordTokenizer:
    """One token per whitespace-separated word; lowercases on decode like the v1 BabyLM tokenizer."""

    def __init__(self):
        self._vocab: dict[str, int] = {}

    def __call__(self, prompt, add_special_tokens=True):
        del add_special_tokens
        ids = [self._vocab.setdefault(word, len(self._vocab) + 1) for word in prompt.split()]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        words = {index: word for word, index in self._vocab.items()}
        return " ".join(words[i] for i in ids).lower()


LONG_PROMPT = "\n".join(
    [
        "Task: map the command to one mobile tool call.",
        "Tools: t1(); t2(a); t3(a, b); t4(a, b, c); t5(); t6(a); t7(a)",
        "Command: turn on the flashlight",
        "TOOL:",
    ]
)


def test_long_prompt_keeps_the_command_and_cue_like_training():
    tokenizer = WordTokenizer()

    inputs = tokenize_prompt_for_generation(tokenizer, LONG_PROMPT, model_max_length=10, max_new_tokens=4)

    assert tokenizer.decode(inputs.input_ids) == "command: turn on the flashlight tool:"
    assert inputs.command_visible is True


def test_prompt_cut_only_in_the_header_still_shows_the_command():
    tokenizer = WordTokenizer()

    inputs = tokenize_prompt_for_generation(tokenizer, LONG_PROMPT, model_max_length=9, max_new_tokens=4)

    assert tokenizer.decode(inputs.input_ids) == "turn on the flashlight tool:"
    assert inputs.command_visible is True


def test_prompt_cut_inside_the_command_is_kept_and_flagged():
    tokenizer = WordTokenizer()

    inputs = tokenize_prompt_for_generation(tokenizer, LONG_PROMPT, model_max_length=7, max_new_tokens=4)

    assert tokenizer.decode(inputs.input_ids) == "the flashlight tool:"
    assert inputs.command_visible is False
    assert inputs.prompt_tokens_total == 26
    assert inputs.prompt_tokens_kept == 3


def test_prompt_that_loses_its_output_cue_raises():
    prompt = "Command: turn on the flashlight\nJSON output:"

    with pytest.raises(ValueError, match="output cue"):
        tokenize_prompt_for_generation(WordTokenizer(), prompt, model_max_length=5, max_new_tokens=4)


TWO_CALL_RECORD = MobileActionRecord(
    id="mobile-actions-000001",
    split="eval",
    tools=[],
    messages=[
        {"role": "developer", "content": "date line"},
        {"role": "user", "content": "Turn on the flashlight and open wifi settings."},
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "turn_on_flashlight", "arguments": {}}},
                {"function": {"name": "open_wifi_settings", "arguments": {}}},
            ],
        },
    ],
)
INPUTS = PromptInputs(input_ids=[1, 2], prompt_tokens_total=5, prompt_tokens_kept=2, command_visible=True)


def test_prediction_row_keeps_every_gold_call_and_the_old_first_call_field():
    row = prediction_row(TWO_CALL_RECORD, "tool=turn_on_flashlight", INPUTS, n_generated=7, max_new_tokens=64)

    assert row["gold"]["name"] == "turn_on_flashlight"
    assert row["gold_calls"] == [
        {"name": "turn_on_flashlight", "arguments": {}},
        {"name": "open_wifi_settings", "arguments": {}},
    ]
    assert row["prediction"]["name"] == "turn_on_flashlight"
    assert row["raw_text"] == "tool=turn_on_flashlight"
    assert row["command_visible"] is True
    assert row["prompt_tokens_kept"] == 2
    assert row["n_generated_tokens"] == 7
    assert row["hit_cap"] is False


def test_prediction_row_flags_outputs_that_used_every_new_token():
    row = prediction_row(TWO_CALL_RECORD, "tool=turn_on", INPUTS, n_generated=64, max_new_tokens=64)

    assert row["hit_cap"] is True


def test_an_empty_eval_slice_still_writes_its_files(tmp_path, monkeypatch):
    # No row is generated, so max_new_tokens is never read (as before, a bad value does not matter).
    import transformers
    import yaml

    import babyactionlm.evaluate as evaluate

    class Model:
        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: Model())
    monkeypatch.setattr(evaluate, "load_mobile_actions", lambda: [])
    paths = {key: tmp_path / name for key, name in
             (("raw_predictions_path", "raw.jsonl"), ("summary_path", "summary.csv"), ("per_tool_path", "per_tool.csv"))}
    config = tmp_path / "eval.yaml"
    config.write_text(yaml.safe_dump({"model_dir": "m", "max_new_tokens": "unset", **{k: str(v) for k, v in paths.items()}}))

    evaluate.evaluate_from_config(config)

    assert all(path.exists() for path in paths.values())
    assert paths["raw_predictions_path"].read_text(encoding="utf-8") == ""
