"""The v2 tokenizer: byte-level BPE recipe, hard-gate checks and report metrics.

Ticket 09. Recipe: BPE with no unknown token and no normalizer, a ByteLevel
pre-tokenizer and decoder (GPT-2 regex, no prefix space), trained with the full 256-byte
initial alphabet. Special tokens: ``<|endoftext|>`` (EOS), ``<pad>``, ``<|doc|>``; no BOS.

Interface: ``train_byte_bpe`` and ``check_tokenizer``. ``check_tokenizer`` takes any Hugging
Face fast tokenizer, so the same checks measure the old tokenizer.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from babyactionlm.data import MobileActionRecord, gold_calls
from babyactionlm.formatting import COMMAND_HEADER, format_target, render_prompt
from babyactionlm.metrics_v2 import score_rows, tokenizer_ceiling_rows
from babyactionlm.target_formats import TARGET_FORMATS, target_format

EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<pad>"
DOC_TOKEN = "<|doc|>"
SPECIAL_TOKENS = (EOS_TOKEN, PAD_TOKEN, DOC_TOKEN)

_ADVERSARIAL = (
    "Email Anya.Sharma+work@example.co.in now", "+44 (0)20 7946-0958", 'C:\\Users\\x "quoted" \\n',
    "https://maps.google.com/?q=Caf%C3%A9+Z%C3%BCrich&z=15", "50% off", "2025-06-06T14:00:00+02:00",
    "Zoë Ñúñez — Café ‘Ünïcode’", "Tab\there\nnewline", "Emoji 📞🔦 ok", "東京駅で会いましょう", "Δ λ Ж",
    '{"name":"send_email","arguments":{"to":"a@b.c","body":"x\\"y"}}', "  leading and trailing  ", "",
)


def train_byte_bpe(texts: Iterable[str], vocab_size: int = 8000, split_digits: bool = False) -> PreTrainedTokenizerFast:
    """Train the v2 byte-level BPE on ``texts`` and wrap it for ``transformers``.

    ``split_digits`` puts every digit in its own pre-token first (the comparison-table variant).
    """
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = None
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    if split_digits:
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), byte_level])
    else:
        tok.pre_tokenizer = byte_level
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        additional_special_tokens=[DOC_TOKEN],
        clean_up_tokenization_spaces=False,
    )


def argument_values(records: Sequence[MobileActionRecord]) -> list[str]:
    """Return every distinct string argument value of the records, sorted."""
    return sorted({v for r in records for call in gold_calls(r) for v in call.arguments.values() if isinstance(v, str)})


def check_tokenizer(
    tokenizer: Any,
    records: Sequence[MobileActionRecord],
    held_out: Mapping[str, Sequence[MobileActionRecord]],
    adversarial: Sequence[str] = _ADVERSARIAL,
) -> dict[str, Any]:
    """Run the hard gate and the two record-based report numbers on a tokenizer.

    ``records`` are all rows: their argument values must round-trip, and every prompt (tool
    list on and off) + target pair in every format must keep its token boundary. ``held_out``
    maps a split name to its rows: their prompts and targets must round-trip, and each split
    gets an exact-match ceiling per format. ``adversarial`` strings must round-trip too.

    Returns ``{"gate": {...}, "exact_match_ceiling": {"<split>/<format>": rate},
    "copy_consistency": {format: {"consistent", "checked"}}}``. ``gate["passed"]`` is true only if
    every gate check passes. Copy consistency gives counts, not a share, because ``checked`` can be 0.
    """
    formats = tuple(TARGET_FORMATS)
    held_out_rows = [r for rows in held_out.values() for r in rows]
    prompts = [render_prompt(r, include_tool_list=tools) for r in held_out_rows for tools in (False, True)]
    texts = prompts + [format_target(r, f) for r in held_out_rows for f in formats]
    pairs = [
        (render_prompt(r, include_tool_list=tools), format_target(r, f))
        for r in records
        for f in formats
        for tools in (False, True)
    ]
    values = argument_values(records)
    missing = _missing_byte_symbols(tokenizer)
    adversarial_fails = _round_trip_failures(tokenizer, adversarial)
    value_fails = _round_trip_failures(tokenizer, values)
    text_fails = _round_trip_failures(tokenizer, texts)
    boundary = _boundary_mismatches(tokenizer, pairs)
    specials = _special_token_problems(tokenizer)
    gate = {
        "passed": not (missing or adversarial_fails or value_fails or text_fails or boundary or specials),
        "missing_bytes": len(missing),
        "adversarial_round_trip": f"{len(adversarial) - len(adversarial_fails)}/{len(adversarial)}",
        "argument_value_round_trip": 1 - len(value_fails) / len(values),
        "heldout_text_round_trip": 1 - len(text_fails) / len(texts),
        "boundary_consistency": 1 - len(boundary) / len(pairs),
        "special_token_problems": specials,
        "examples": {
            "adversarial_fails": adversarial_fails[:5],
            "value_fails": value_fails[:5],
            "text_fails": [t[:120] for t in text_fails[:3]],
            "boundary_fails": [list(p) for p in boundary[:3]],
        },
    }
    copy = {}
    for f in formats:
        consistent, checked = _copy_consistency(tokenizer, records, f)
        copy[f] = {"consistent": consistent, "checked": checked}
    return {
        "gate": gate,
        "exact_match_ceiling": {
            f"{split}/{f}": _exact_match_ceiling(tokenizer, rows, f) for split, rows in held_out.items() for f in formats
        },
        "copy_consistency": copy,
    }


def _ids(tokenizer: Any, text: str) -> list[int]:
    """Encode ``text`` without special tokens."""
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _missing_byte_symbols(tokenizer: Any) -> list[str]:
    """Return the byte-level symbols (one per byte) that are not vocab tokens."""
    vocab = tokenizer.get_vocab()
    return [symbol for symbol in pre_tokenizers.ByteLevel.alphabet() if symbol not in vocab]


def _round_trip_failures(tokenizer: Any, texts: Sequence[str]) -> list[str]:
    """Return the texts that do not survive encode -> decode(skip_special_tokens=True) exactly.

    Decoding with ``skip_special_tokens=True`` also catches a tokenizer that deletes normal text.
    """
    return [text for text in texts if tokenizer.decode(_ids(tokenizer, text), skip_special_tokens=True) != text]


def _boundary_mismatches(tokenizer: Any, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Return the (prompt, target) pairs where ``encode(prompt) + encode(target) != encode(prompt + target)``.

    Training encodes prompt and target separately; generation continues the prompt. A
    mismatch means the two disagree on how the target starts.
    """
    return [
        (prompt, target)
        for prompt, target in pairs
        if _ids(tokenizer, prompt) + _ids(tokenizer, target) != _ids(tokenizer, prompt + target)
    ]


def _special_token_problems(tokenizer: Any) -> list[str]:
    """Describe every special token that is missing, not marked special, or not a single id.

    Also flags special tokens the tokenizer has beyond ``SPECIAL_TOKENS``. An empty list passes.
    """
    problems = []
    registered = set(tokenizer.all_special_tokens)
    for token in SPECIAL_TOKENS:
        if token not in registered:
            problems.append(f"{token} is not a special token")
            continue
        ids = _ids(tokenizer, token)
        if len(ids) != 1:
            problems.append(f"{token} encodes to {len(ids)} ids, not 1")
    problems.extend(f"unexpected special token {token}" for token in sorted(registered - set(SPECIAL_TOKENS)))
    return problems


def _exact_match_ceiling(tokenizer: Any, records: Sequence[MobileActionRecord], format_name: str) -> float:
    """Return the best ``exact_call`` a model can reach: score each gold target after a round trip.

    A model can only emit what the tokenizer can decode, so a target that does not survive
    encode -> decode caps exact match. Scored with ``metrics_v2`` like a real prediction.
    """
    fmt = target_format(format_name)
    rows = tokenizer_ceiling_rows(
        [gold_calls(record) for record in records],
        [format_target(record, format_name) for record in records],
        lambda text: tokenizer.decode(_ids(tokenizer, text), skip_special_tokens=True),
        fmt.parse,
        fmt.metrics_format,
    )
    return float(score_rows(rows)["summary"]["exact_call"])


def _span_ids(tokenizer: Any, text: str, start: int, end: int) -> list[int]:
    """Return the ids of the tokens that overlap ``text[start:end]``."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [i for i, (a, b) in zip(encoded["input_ids"], encoded["offset_mapping"]) if a < end and b > start]


def _copy_consistency(tokenizer: Any, records: Sequence[MobileActionRecord], format_name: str) -> tuple[int, int]:
    """Count argument values tokenized identically in the prompt's command and in the target.

    Returns (consistent, checked). Only values that appear verbatim in the command and, as a
    JSON string, in the target are checked (both formats quote values with ``json.dumps``).
    The prompt and the target are encoded separately, as in training.
    """
    consistent = checked = 0
    for record in records:
        prompt = render_prompt(record)
        target = format_target(record, format_name)
        command_start = prompt.index(COMMAND_HEADER)
        for call in gold_calls(record):
            for value in call.arguments.values():
                if not isinstance(value, str) or not value:
                    continue
                p_start = prompt.find(value, command_start)
                t_start = target.find(json.dumps(value, ensure_ascii=False))
                if p_start < 0 or t_start < 0:
                    continue
                checked += 1
                in_prompt = _span_ids(tokenizer, prompt, p_start, p_start + len(value))
                in_target = _span_ids(tokenizer, target, t_start + 1, t_start + 1 + len(value))
                consistent += in_prompt == in_target
    return consistent, checked
