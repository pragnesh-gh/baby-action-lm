import pytest

from babyactionlm.evaluate import tokenize_prompt_for_generation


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
