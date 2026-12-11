"""Train, gate and compare the v2 tokenizer candidates.

Ticket 09. The script trains three byte-level BPE candidates on ``outputs/corpora/tokenizer_T1.txt``:
8k (the chosen tokenizer), 16k, and 8k with digit splitting. The last two are for the comparison table only.
It runs the hard gate on each candidate and on the old tokenizer, and stops if the 8k candidate fails.
It writes the comparison table to ``outputs/tokenizer/report.md`` and ``report.json``, and copies
them to ``results/tokenizer/``. It saves the chosen tokenizer in Hugging Face format to
``outputs/tokenizer/bytebpe8k/``.

Usage (repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python scripts/train_tokenizer.py
Then run the preflight again with both tokenizers:
    python -m babyactionlm.preflight --tokenizer old=../Assignments/Main/models/babyB/final/final \\
        --tokenizer new=outputs/tokenizer/bytebpe8k
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

from transformers import AutoTokenizer

from babyactionlm.data import MobileActionRecord, load_mobile_actions, split_train_validation
from babyactionlm.files import sha256_file
from babyactionlm.formatting import extract_user_command, format_target, render_prompt
from babyactionlm.preflight import MAX_LENGTH, Setting, example_length, percentile
from babyactionlm.target_formats import TARGET_FORMATS
from babyactionlm.tokenizer_v2 import DOC_TOKEN, SPECIAL_TOKENS, argument_values, check_tokenizer, train_byte_bpe

CORPUS = Path("outputs/corpora/tokenizer_T1.txt")
PROSE = Path("outputs/corpora/B_pretrain.txt")
OLD = Path("../Assignments/Main/models/babyB/final/final")
OUT = Path("outputs/tokenizer")
RESULTS = Path("results/tokenizer")
CHOSEN = "bytebpe8k"
CANDIDATES = {
    "bytebpe8k": (8000, False),
    "bytebpe16k": (16000, False),
    "bytebpe8k_digits": (8000, True),
}
FORMATS = tuple(TARGET_FORMATS)

EYEBALL = ["jane.doe@corp.com", "+1 555-234-9876", "2025-06-05T15:00:00"]


def corpus_chunks(path: Path, chunk_chars: int = 1_000_000) -> Iterator[str]:
    """Yield the corpus in pieces of about 1M characters, cut at line ends. No character is lost."""
    text = path.read_text(encoding="utf-8")
    start = 0
    while start < len(text):
        end = text.find("\n", start + chunk_chars)
        end = len(text) if end < 0 else end + 1
        yield text[start:end]
        start = end


def prose_sample(path: Path, n: int = 2000, seed: int = 0) -> list[str]:
    """Return ``n`` random non-empty paragraphs of the B pretraining corpus."""
    paragraphs = [p for p in path.read_text(encoding="utf-8").split("\n\n") if p.strip() and not p.startswith(DOC_TOKEN)]
    return random.Random(seed).sample(paragraphs, n)


def tokens_per_char(tokenizer: Any, texts: Sequence[str]) -> float:
    """Return the total tokens divided by the total characters."""
    tokens = sum(len(ids) for ids in tokenizer(list(texts), add_special_tokens=False)["input_ids"])
    return tokens / sum(len(t) for t in texts)


def measure(tokenizer: Any, records: dict[str, list[MobileActionRecord]], prose: list[str]) -> dict[str, Any]:
    """Return the gate result and the report-only numbers of one tokenizer, in report order.

    ``check_tokenizer`` runs the gate with its own 14 adversarial strings (audit 02).
    """
    rows = records["all"]
    checks = check_tokenizer(tokenizer, rows, {split: records[split] for split in ("validation", "eval")})
    out: dict[str, Any] = {"gate": checks["gate"], "vocab_size": len(tokenizer)}
    out["tokens_per_char"] = {
        "command": tokens_per_char(tokenizer, [extract_user_command(r) for r in rows]),
        "prompt_v2": tokens_per_char(tokenizer, [render_prompt(r) for r in rows]),
        **{f: tokens_per_char(tokenizer, [format_target(r, f) for r in rows]) for f in FORMATS},
        "prose": tokens_per_char(tokenizer, prose),
    }
    out["length"] = {}
    for f in FORMATS:
        setting = Setting(tokenizer="any", target_format=f, include_tool_list=False)
        lengths = [example_length(r, setting, tokenizer) for r in rows]
        out["length"][f] = {
            "max": max(lengths),
            "p99": percentile(lengths, 0.99),
            "over_512": sum(n > MAX_LENGTH for n in lengths),
        }
    out["exact_match_ceiling"] = checks["exact_match_ceiling"]
    out["copy_consistency"] = {
        f: {"share": counts["consistent"] / counts["checked"], "checked": counts["checked"]}
        for f, counts in checks["copy_consistency"].items()
    }
    out["splits"] = {text: _tokens(tokenizer, text) for text in EYEBALL}
    out["splits_with_space"] = {text: _tokens(tokenizer, " " + text) for text in EYEBALL}
    return out


def _tokens(tokenizer: Any, text: str) -> list[str]:
    """Return the token strings of ``text``, without special tokens."""
    return tokenizer.convert_ids_to_tokens(tokenizer(text, add_special_tokens=False)["input_ids"])


def _pretty(tokens: list[str]) -> str:
    """Show byte-level symbols in a readable form: Ġ is a space, Ċ is a newline."""
    return " · ".join(t.replace("Ġ", "␣").replace("Ċ", "⏎") for t in tokens)


def render_markdown(report: dict[str, Any]) -> str:
    """Return the comparison table as Markdown."""
    names = list(report["tokenizers"])
    t = report["tokenizers"]

    def row(label: str, fn) -> str:
        return f"| {label} | " + " | ".join(fn(t[n]) for n in names) + " |"

    pct = lambda x: f"{100 * x:.2f}%"  # noqa: E731
    lines = [
        "# Tokenizer comparison (v2 ticket 09)",
        "",
        f"Trained on `{report['corpus']}` ({report['corpus_bytes']:,} B, sha256 `{report['corpus_sha256'][:16]}…`). "
        f"Chosen: **{report['chosen']}** (G09-1). 16k and 8k+digits are for this table only; `old` is the v1 tokenizer "
        "of old A and B (identical files). Rows: "
        f"{report['rows']['all']:,} total, validation {report['rows']['validation']}, eval {report['rows']['eval']}.",
        "",
        "## Hard gate (G09-6)",
        "",
        "| Check | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
        row("**Gate passed**", lambda d: "**yes**" if d["gate"]["passed"] else "no"),
        row("Byte symbols missing (of 256)", lambda d: str(d["gate"]["missing_bytes"])),
        row("Adversarial strings round trip", lambda d: d["gate"]["adversarial_round_trip"]),
        row(f"Argument values round trip ({report['n_values']:,} distinct)", lambda d: pct(d["gate"]["argument_value_round_trip"])),
        row("Validation + eval prompts (tool list on/off) and targets round trip", lambda d: pct(d["gate"]["heldout_text_round_trip"])),
        row("Boundary consistency (all rows × 2 formats × tool list on/off)", lambda d: pct(d["gate"]["boundary_consistency"])),
        row("Special-token problems", lambda d: "; ".join(d["gate"]["special_token_problems"]) or "none"),
        "",
        "## Report-only numbers (G09-7)",
        "",
        "| Measure | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
        row("Vocab size", lambda d: f"{d['vocab_size']:,}"),
    ]
    for key in ("command", "prompt_v2", *FORMATS, "prose"):
        lines.append(row(f"Tokens/char: {key}", lambda d, k=key: f"{d['tokens_per_char'][k]:.3f}"))
    for f in FORMATS:
        lines.append(row(f"Prompt+target+EOS max / p99 ({f})", lambda d, f=f: f"{d['length'][f]['max']} / {d['length'][f]['p99']}"))
        lines.append(row(f"Rows over 512 ({f})", lambda d, f=f: str(d["length"][f]["over_512"])))
    for key in next(iter(t.values()))["exact_match_ceiling"]:
        lines.append(row(f"Exact-match ceiling {key}", lambda d, k=key: pct(d["exact_match_ceiling"][k])))
    for f in FORMATS:
        lines.append(row(f"Copy consistency ({f})", lambda d, f=f: pct(d["copy_consistency"][f]["share"])))
    lines += ["", "Copy consistency: share of argument values (found verbatim in the command and quoted in the target) "
              "that get the same token ids in both places. It is lower for the new tokenizers because they keep the "
              "space: in the command a value follows a space (`␣j·ane`), in the target a quote (`j·ane`), so the first "
              "token differs. The old tokenizer's `Strip` normalizer happens to hide this for values at the start of "
              "a pre-token. The model has to learn that mapping; the round trip is unaffected.",
              "",
              "Exact-match ceiling: `metrics_v2` `exact_call` when every gold target is passed through "
              "encode → decode and scored as the prediction. The ticket's \"about 30%\" for the old tokenizer was "
              "measured on the v1 single-call `json_v1` targets; the v2 targets hold every call and are compact "
              "JSON or function-style, so more rows contain a character the old tokenizer loses.",
              "",
              "Prose: 2,000 random paragraphs of `B_pretrain.txt` (seed 0); part of that text is also in the "
              "tokenizer corpus.", "", "## Example splits", ""]
    for s in EYEBALL:
        lines.append(f"`{s}` (␣ = space):")
        lines.append("")
        for n in names:
            lines.append(f"- {n}: `{_pretty(t[n]['splits'][s])}` · after a space: `{_pretty(t[n]['splits_with_space'][s])}`")
        lines.append("")
    lines += ["## Saved tokenizer", "", f"`{report['saved']['path']}` — `tokenizer.json` sha256 `{report['saved']['sha256']}`.",
              f"Special tokens: {', '.join(f'`{s}`' for s in SPECIAL_TOKENS)} (EOS = `{SPECIAL_TOKENS[0]}`, no BOS).", ""]
    return "\n".join(lines)


def save_fast(tokenizer: Any, path: Path) -> None:
    """Save in HF format and set the class to ``PreTrainedTokenizerFast``.

    ``save_pretrained`` drops "Fast" from the class name.
    """
    tokenizer.save_pretrained(path)
    config_path = path / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    """Train the candidates, gate and measure them, and write the report.

    The gate and the measures use the saved tokenizer files, not the objects in memory.
    If the chosen tokenizer fails the gate, main deletes its folder, so later steps cannot load it.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    records_all = load_mobile_actions()
    _, validation = split_train_validation(records_all)
    records = {"all": records_all, "validation": validation, "eval": [r for r in records_all if r.split == "eval"]}
    prose = prose_sample(PROSE)

    tokenizers: dict[str, Any] = {}
    for name, (vocab_size, digits) in CANDIDATES.items():
        print(f"training {name} ...", flush=True)
        trained = train_byte_bpe(corpus_chunks(CORPUS), vocab_size=vocab_size, split_digits=digits)
        save_fast(trained, args.out / name)
        tokenizers[name] = AutoTokenizer.from_pretrained(args.out / name)
    tokenizers["old"] = AutoTokenizer.from_pretrained(OLD)

    report: dict[str, Any] = {
        "corpus": str(CORPUS).replace("\\", "/"),
        "corpus_bytes": CORPUS.stat().st_size,
        "corpus_sha256": sha256_file(CORPUS),
        "chosen": CHOSEN,
        "rows": {k: len(v) for k, v in records.items()},
        "n_values": len(argument_values(records_all)),
        "saved": {"path": f"{args.out.as_posix()}/{CHOSEN}", "sha256": sha256_file(args.out / CHOSEN / "tokenizer.json")},
        "tokenizers": {},
    }
    for name, tok in tokenizers.items():
        print(f"measuring {name} ...", flush=True)
        report["tokenizers"][name] = measure(tok, records, prose)
        print(f"  gate passed: {report['tokenizers'][name]['gate']['passed']}", flush=True)

    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {args.out / 'report.md'}")
    if not report["tokenizers"][CHOSEN]["gate"]["passed"]:
        print(json.dumps(report["tokenizers"][CHOSEN]["gate"], indent=2, ensure_ascii=False))
        shutil.rmtree(args.out / CHOSEN)
        sys.exit(f"GATE FAILED for {CHOSEN}: stop and re-grill (G09-6)")
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in ("report.md", "report.json"):
        shutil.copyfile(args.out / name, RESULTS / name)
    print(f"copied the report to {RESULTS}")


if __name__ == "__main__":
    main()
