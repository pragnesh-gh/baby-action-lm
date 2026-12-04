from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from babyactionlm.data import to_records
from babyactionlm.tokenizer_v2 import check_tokenizer, train_byte_bpe

CORPUS = [
    "Date: 2025-06-04 (Wednesday) 15:29\nCommand: Email Jane at jane.doe@corp.com\nOutput:\n",
    '[{"name": "send_email", "arguments": {"to": "jane.doe@corp.com"}}]',
    'show_map(query="Paris")',
    "It was the best of times, it was the worst of times.",
] * 20

ADVERSARIAL = ["Email Anya.Sharma+work@example.co.in", "50% off", "C:\\Users\\x", "Tab\there\nnewline", "Zoë — Café"]

DEVELOPER = "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2025-06-04T15:29:23\nDay of week is Wednesday\n"


def _map_record(query, command=None):
    return to_records([
        {
            "metadata": "eval",
            "tools": [],
            "messages": [
                {"role": "developer", "content": DEVELOPER},
                {"role": "user", "content": command or f"Map {query}"},
                {"role": "assistant", "tool_calls": [{"function": {"name": "show_map", "arguments": {"query": query}}}]},
            ],
        }
    ])


def _check(tokenizer, records, adversarial=()):
    """Check a tokenizer with ``records`` as all rows and as the one held-out split ``eval``."""
    return check_tokenizer(tokenizer, records, {"eval": records}, adversarial)


def _lowercasing_tokenizer() -> PreTrainedTokenizerFast:
    """The old tokenizer's flaws in miniature: lowercases, and only knows bytes it saw in training."""
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["hello world"] * 5, trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"]))
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>")


def _byte_tokenizer(merges=(), split_words=True) -> PreTrainedTokenizerFast:
    """Every byte is a token; ``merges`` adds merged tokens on top.

    With ``split_words=False`` the whole text is one pre-token, so merges can cross word and
    line boundaries.
    """
    vocab = {symbol: i for i, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    for left, right in merges:
        vocab[left + right] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=list(merges)))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=split_words)
    tok.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=tok)


def test_gate_catches_a_lowercasing_tokenizer_with_missing_bytes():
    gate = _check(_lowercasing_tokenizer(), _map_record("Paris"), ["Hello", "hello"])["gate"]

    assert gate["passed"] is False
    # It saw only the 8 byte symbols of "hello world" (the space is "Ġ").
    assert gate["missing_bytes"] == 256 - 8
    assert gate["adversarial_round_trip"] == "1/2"
    assert gate["examples"]["adversarial_fails"] == ["Hello"]
    assert gate["argument_value_round_trip"] == 0.0  # "Paris" comes back as "paris"
    assert gate["heldout_text_round_trip"] == 0.0


def test_byte_bpe_recipe_covers_every_byte_and_round_trips():
    tok = train_byte_bpe(CORPUS, vocab_size=400)
    records = _map_record('Café "Zürich" +1 @x 📞')
    gate = _check(tok, records, ADVERSARIAL + ["", "  leading and trailing  ", "Emoji 📞 東京"])["gate"]

    assert gate["missing_bytes"] == 0
    assert gate["adversarial_round_trip"] == "8/8"
    assert gate["argument_value_round_trip"] == 1.0
    assert gate["heldout_text_round_trip"] == 1.0
    assert gate["passed"] is True


def test_boundary_check_flags_pairs_whose_joint_encoding_differs():
    # A merge of the prompt's last newline ("Ċ") with the "[" that starts a JSON target.
    tok = _byte_tokenizer([("Ċ", "[")], split_words=False)
    gate = _check(tok, _map_record("Paris"))["gate"]

    # 1 row x 2 formats x tool list on/off: both json_v2 pairs differ, both func_v1 pairs match.
    assert gate["boundary_consistency"] == 0.5
    assert all(target.startswith("[") for _, target in gate["examples"]["boundary_fails"])
    assert gate["passed"] is False


def test_special_token_check_flags_missing_or_split_special_tokens():
    problems = _check(_lowercasing_tokenizer(), _map_record("Paris"))["gate"]["special_token_problems"]

    assert any("<pad>" in p for p in problems)
    assert any("<|doc|>" in p for p in problems)
    assert not any("<|endoftext|>" in p for p in problems)


def test_byte_bpe_recipe_keeps_prompt_target_boundary_and_special_tokens_whole():
    tok = train_byte_bpe(CORPUS, vocab_size=400)
    gate = _check(tok, _map_record("Paris") + _map_record("jane.doe@corp.com"))["gate"]

    assert gate["boundary_consistency"] == 1.0
    assert gate["special_token_problems"] == []
    assert len(tok("<|doc|> pg1342", add_special_tokens=False)["input_ids"]) > 1
    assert tok("<|doc|> pg1342", add_special_tokens=False)["input_ids"][0] == tok.convert_tokens_to_ids("<|doc|>")


def test_exact_match_ceiling_is_zero_when_decoding_cannot_restore_the_target():
    records = _map_record("Paris")

    assert _check(_lowercasing_tokenizer(), records)["exact_match_ceiling"] == {"eval/json_v2": 0.0, "eval/func_v1": 0.0}
    assert _check(_byte_tokenizer(), records)["exact_match_ceiling"] == {"eval/json_v2": 1.0, "eval/func_v1": 1.0}


def test_copy_consistency_counts_values_tokenized_the_same_in_command_and_target():
    records = _map_record("x")

    # Byte tokens only: "x" is one token in both places.
    assert _check(_byte_tokenizer(), records)["copy_consistency"]["json_v2"] == {"consistent": 1, "checked": 1}
    # " x" ("Ġx") merges in the command ("Map x") but the target has '"x"', so the ids differ.
    assert _check(_byte_tokenizer([("Ġ", "x")]), records)["copy_consistency"]["json_v2"] == {"consistent": 0, "checked": 1}


def test_rows_without_a_verbatim_copy_still_get_the_gate_and_the_ceiling():
    # The value "Paris" is not in the command, so no value is checked for copy consistency.
    records = _map_record("Paris", command="Show me the capital of France")

    checks = _check(_byte_tokenizer(), records)

    assert checks["copy_consistency"] == {f: {"consistent": 0, "checked": 0} for f in ("json_v2", "func_v1")}
    assert checks["gate"]["argument_value_round_trip"] == 1.0
    assert checks["exact_match_ceiling"] == {"eval/json_v2": 1.0, "eval/func_v1": 1.0}
