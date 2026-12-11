import pytest
import torch

from babyactionlm.train import ExampleTooLong, DynamicPaddingCollator, build_causal_lm_features, check_fits


class TinyTokenizer:
    """Whitespace tokenizer. Its eos text must never be tokenized: only eos_token_id is used."""

    eos_token = "<eos>"
    eos_token_id = 99
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        vocab = {"A": 10, "B": 11, "C": 12, "X": 20, "Y": 21}
        return {"input_ids": [vocab[token] for token in text.split()]}


def test_build_causal_lm_features_appends_eos_id_and_masks_only_the_prompt():
    features = build_causal_lm_features("A B C", "X Y", TinyTokenizer(), max_length=8)

    assert features == {
        "input_ids": [10, 11, 12, 20, 21, 99],
        "labels": [-100, -100, -100, 20, 21, 99],
        "attention_mask": [1, 1, 1, 1, 1, 1],
    }


def test_build_causal_lm_features_raises_instead_of_truncating():
    with pytest.raises(ExampleTooLong):
        build_causal_lm_features("A B C", "X Y", TinyTokenizer(), max_length=5)


def test_check_fits_returns_the_full_length_including_eos():
    assert check_fits("A B C", "X Y", TinyTokenizer(), max_length=6) == 6
    with pytest.raises(ExampleTooLong, match="7 > 6"):
        check_fits("A B C", "X Y A", TinyTokenizer(), max_length=6)


def test_dynamic_padding_collator_pads_to_the_longest_example_in_the_batch():
    short = build_causal_lm_features("A", "X", TinyTokenizer(), max_length=512)
    long = build_causal_lm_features("A B C", "X Y", TinyTokenizer(), max_length=512)

    batch = DynamicPaddingCollator(pad_token_id=0)([short, long])

    assert batch["input_ids"].tolist() == [[10, 20, 99, 0, 0, 0], [10, 11, 12, 20, 21, 99]]
    assert batch["labels"].tolist() == [[-100, 20, 99, -100, -100, -100], [-100, -100, -100, 20, 21, 99]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]]
    assert batch["input_ids"].dtype == torch.long
