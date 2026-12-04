"""Build the tokenizer corpus and the C pretraining corpus.

Ticket 08. The script writes these files to outputs/corpora/ (git-ignored):
- tokenizer_T1.txt: about 16.7 MB of mix T1 (audit 06). A blank line separates the parts.
- C_pretrain.txt: B with about half of its book bytes (seed 42) replaced by modern prose
  (FineWeb-Edu, modern Gutenberg, Common Voice). C has exactly the size of B.
- A_pretrain.txt, B_pretrain.txt: the A and B books, cleaned without Unicode normalization.
- MANIFEST.md, spot_check.md, leakage_5gram.csv, nfkc_counts.csv, leakage_dropped.txt.
  The script also copies MANIFEST.md and the two CSVs to results/corpora/.
The script drops each line that shares an 8-gram with a validation or eval command.
It keeps the downloads in outputs/corpora/cache/. Run it from the repo root, online (not HF_HUB_OFFLINE):

    PYTHONPATH=src USE_TF=0 python scripts/build_corpora.py --gutenberg-dir ../Assignments/Main/data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from babyactionlm.corpus import LeakageChecker, OverlapReport, clean_text, nfkc_changes
from babyactionlm.data import load_mobile_actions, split_records, split_train_validation
from babyactionlm.files import sha256_file
from babyactionlm.formatting import extract_user_command, format_example

SEED = 42
MB = 1_000_000
OUT = Path("outputs/corpora")
CACHE = OUT / "cache"
RESULTS = Path("results/corpora")

TOKENIZER_MIX = {
    "gutenberg_ab": 6 * MB,
    "mobile_actions_train": 5 * MB,
    "fineweb_edu": 3 * MB,
    "modern_gutenberg": 1 * MB,
    "common_voice": 800_000,
    "massive": 400_000,
    "sgd": 300_000,
    "android_control": 200_000,
}
C_DROP_FRACTION = 0.5
PG_SHARE = 0.30
CV_SHARE = 0.15
CV_BLOCK_LINES = 100
TARGET_FORMATS = ("json_v2", "func_v1")

FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_CONFIG = "sample-10BT"
FINEWEB_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_POOL_BYTES = 9 * MB
FINEWEB_BUFFER = 10_000
CV_URL = ("https://raw.githubusercontent.com/common-voice/common-voice/"
          "a15d5c520200d0369cd9f5adf17fcbb4e54847b7/server/data/en/sentence-collector.txt")
SGD_URL = ("https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/"
           "e852981ae34990f4358979625854259302feaa78/train/dialogues_{:03d}.json")
MASSIVE_URL = "https://huggingface.co/api/datasets/mteb/amazon_massive_intent/parquet/en/train/0.parquet"
ANDROID_CONTROL_URL = "https://huggingface.co/api/datasets/ckg/AndroidControlParsed-20k/parquet/default/train/0.parquet"
PG_URL = "https://gutenberg.pglaf.org/cache/epub/{0}/pg{0}.txt"

A_BOOKS = ("pg11", "pg43", "pg145")
MODERN_PG = {
    18137: "Little Fuzzy, H. Beam Piper (1962)",
    20727: "The Cosmic Computer, H. Beam Piper (1963)",
    20728: "Space Viking, H. Beam Piper (Analog 1962-63)",
    19445: "Omnilingual, H. Beam Piper (Astounding 1957)",
    32154: "The Variable Man, Philip K. Dick (1953)",
    32032: "Second Variety, Philip K. Dick (1953)",
    41562: "The Hanging Stranger, Philip K. Dick (1953)",
    50022: "The Wailing Asteroid, Murray Leinster (1960)",
    50999: "Med Ship Man, Murray Leinster (Galaxy 1963)",
    16921: "Plague Ship, Andre Norton (1956)",
    18458: "Star Born, Andre Norton (1957)",
    19145: "The Time Traders, Andre Norton (1958)",
    31979: "The Tunnel Under the World, Frederik Pohl (Galaxy 1955)",
    21279: "2 B R 0 2 B, Kurt Vonnegut (Worlds of If 1962)",
    32040: "Diplomatic Immunity, Robert Sheckley (Galaxy 1953)",
    50819: "A Bad Day for Sales, Fritz Leiber (Galaxy 1953)",
    51082: "Coming Attraction, Fritz Leiber (Galaxy 1950)",
    68377: "Let's Get Together, Isaac Asimov (1956)",
    61259: "The Telephone in America, Bell Telephone System (c. 1955)",
    72572: "Computers - the machines we think with, D. S. Halacy (1962)",
    59316: "Computers on the Farm, USDA Farmers' Bulletin 2277 (1984)",
    14314: "Etiquette, Emily Post (1922)",
}
EXCLUDED_PG = {101: "The Hacker Crackdown (copyrighted, non-commercial)", 118: "Big Dummy's Guide (copyrighted)"}


@dataclass
class Source:
    """One source: where it comes from and the cleaned units (stem, text) it supplies.

    ``pins`` holds one revision or SHA-256 for each download.
    """
    name: str
    licence: str
    urls: list[str]
    pins: list[str]
    units: list[tuple[str, str]] = field(default_factory=list)
    nfkc: Counter = field(default_factory=Counter)
    dropped_lines: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


Report = tuple[str, str, OverlapReport, int]


def size(text: str) -> int:
    return len(text.encode("utf-8"))


def fetch(url: str, name: str) -> tuple[bytes, str]:
    """Download once into the cache; return the bytes and their SHA-256."""
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "babyactionlm-corpus-builder"})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def dedup_key(text: str) -> str:
    return " ".join(text.lower().split())


def numbered_units(prefix: str, texts: list[str]) -> list[tuple[str, str]]:
    """Drop empty and repeated texts, then give each one a numbered stem."""
    units: list[tuple[str, str]] = []
    seen: set[str] = set()
    for text in texts:
        key = dedup_key(text)
        if key and key not in seen:
            seen.add(key)
            units.append((f"{prefix}.{len(units):06d}", text + "\n"))
    return units


def scrub(source: Source, checker: LeakageChecker) -> None:
    """Count the NFKC changes, then drop each line that leaks an 8-gram."""
    kept = []
    for stem, text in source.units:
        source.nfkc.update(nfkc_changes(text))
        text, dropped = checker.drop_leaking_lines(text)
        source.dropped_lines.extend(dropped)
        if text.strip():
            kept.append((stem, text))
    source.units = kept


def doc_block(stem: str, text: str) -> str:
    """B's merge convention: ``<|doc|> <stem>``, a blank line, the text, one newline."""
    return f"<|doc|> {stem}\n\n{text}\n"


def merge_order(stems: Iterable[str]) -> list[str]:
    """Return the book order that ``normalize_and_merge.py --shuffle --seed 42`` gives."""
    files = sorted(f"{stem}.clean.txt" for stem in stems)
    random.Random(SEED).shuffle(files)
    return [name.removesuffix(".clean.txt") for name in files]


def task_examples() -> tuple[list[str], list[str], dict[str, int]]:
    """Return the rendered train examples (prompt v2 + target, both formats) and the held-out commands."""
    records = load_mobile_actions()
    train, validation = split_train_validation(records)
    eval_records = split_records(records)[1]
    examples = []
    for record in train:
        for fmt in TARGET_FORMATS:
            example = format_example(record, fmt)
            examples.append(example.prompt + example.target)
    held_out = [extract_user_command(record) for record in validation + eval_records]
    counts = {"train": len(train), "validation": len(validation), "eval": len(eval_records)}
    return examples, held_out, counts


def gutenberg_ab(gutenberg_dir: Path, checker: LeakageChecker) -> tuple[Source, dict[str, str], list[str]]:
    """Clean the A and B books and write A_pretrain.txt and B_pretrain.txt in the order of ``merge_order``."""
    books = {}
    for folder in ("raw_a", "raw_b"):
        for path in sorted((gutenberg_dir / folder).glob("*.txt")):
            books[path.stem] = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    source = Source("gutenberg_ab", "public domain (pre-1929 Project Gutenberg texts)",
                    ["<--gutenberg-dir>/raw_a and raw_b (the original A/B downloads)"], [])
    for stem in sorted(books):
        raw_path = gutenberg_dir / ("raw_a" if stem in A_BOOKS else "raw_b") / f"{stem}.txt"
        source.urls.append(f"https://www.gutenberg.org/ebooks/{stem.removeprefix('pg')}")
        source.pins.append(f"{stem} sha256 {sha256_file(raw_path)}")
    source.units = [(f"{stem}.clean", text) for stem, text in books.items()]
    scrub(source, checker)

    clean_books = {stem.removesuffix(".clean"): text for stem, text in source.units}
    b_stems = [stem for stem in books if stem not in A_BOOKS]
    for name, stems in (("A", A_BOOKS), ("B", b_stems)):
        text = "".join(doc_block(f"{stem}.clean", clean_books[stem]) for stem in merge_order(stems))
        (OUT / f"{name}_pretrain.txt").write_text(text, encoding="utf-8", newline="\n")
    return source, clean_books, b_stems


def modern_gutenberg() -> tuple[Source, dict[int, str]]:
    """Return the MODERN_PG titles (audit 06, no copyright) and the licence basis of each title."""
    source = Source("modern_gutenberg", "public domain in the US (per title below)", [], [])
    licences: dict[int, str] = {}
    for pg_id in MODERN_PG:
        url = PG_URL.format(pg_id)
        data, digest = fetch(url, f"pg/pg{pg_id}.txt")
        raw = data.decode("utf-8", errors="ignore")
        if pg_id == 14314:
            licences[pg_id] = "published 1922 (before 1929): public domain in the US"
        elif pg_id == 59316:
            licences[pg_id] = "US federal work (USDA Farmers' Bulletin): public domain in the US"
        elif re.search(r"copyright\s+on\s+this\s+publication\s+was\s+renewed", raw, re.I):
            licences[pg_id] = "US copyright not renewed (PG transcriber note)"
        else:
            licences[pg_id] = ("PG clearance only: Gutenberg distributes it as US public domain, but the file has "
                               "no renewal note; not verified here")
        source.urls.append(url)
        source.pins.append(f"pg{pg_id} sha256 {digest}")
        source.units.append((f"pg{pg_id}.clean", clean_text(raw)))
    return source, licences


def fineweb_edu() -> Source:
    """Stream a seeded shuffle of the pinned revision into a cached pool of FINEWEB_POOL_BYTES.

    The stream opens before the pool file, so a failed stream leaves no empty file.
    """
    path = CACHE / "fineweb_edu_pool.jsonl"
    if not path.exists():
        from datasets import load_dataset

        stream = load_dataset(
            FINEWEB_REPO, FINEWEB_CONFIG, split="train", streaming=True, revision=FINEWEB_REVISION
        ).shuffle(seed=SEED, buffer_size=FINEWEB_BUFFER)
        total = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in stream:
                handle.write(json.dumps({"id": row["id"], "text": row["text"]}, ensure_ascii=False) + "\n")
                total += size(row["text"])
                if total >= FINEWEB_POOL_BYTES:
                    break
    source = Source(
        "fineweb_edu", "ODC-By 1.0 (dataset card); CommonCrawl terms of use",
        [f"https://huggingface.co/datasets/{FINEWEB_REPO} ({FINEWEB_CONFIG}, streamed, shuffle seed {SEED}, buffer {FINEWEB_BUFFER})"],
        [f"revision {FINEWEB_REVISION}", f"pool sha256 {sha256_file(path)}"],
        notes=["Text kept as published (FineWeb-Edu is already extracted); only CRLF to LF and strip."],
    )
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        text = row["text"].replace("\r\n", "\n").strip()
        key = dedup_key(text)
        if key and key not in seen:
            seen.add(key)
            doc_id = row["id"].strip("<>").removeprefix("urn:uuid:")
            source.units.append((f"fineweb-edu.{doc_id}", text + "\n"))
    return source


def common_voice() -> Source:
    data, digest = fetch(CV_URL, "common_voice/sentence-collector.txt")
    lines = [line.strip() for line in data.decode("utf-8").splitlines()]
    sentences = [line for line in lines if not line.startswith("#")]
    return Source("common_voice", "CC0 1.0 (server/data/en/LICENSE)", [CV_URL], [f"sha256 {digest}"],
                  numbered_units("commonvoice", sentences))


def massive() -> Source:
    import pyarrow.parquet as pq

    _, digest = fetch(MASSIVE_URL, "massive/en_train.parquet")
    texts = pq.read_table(CACHE / "massive/en_train.parquet", columns=["text"])["text"].to_pylist()
    return Source("massive", "CC BY 4.0 (AmazonScience/massive card; the mteb mirror is tagged Apache-2.0, the original's licence applies)",
                  [MASSIVE_URL], [f"sha256 {digest}"], numbered_units("massive", [str(text) for text in texts]))


def sgd() -> Source:
    source = Source("sgd", "CC BY-SA 4.0 (README and LICENSE.txt)", [], [])
    utterances: list[str] = []
    for number in range(1, 6):
        url = SGD_URL.format(number)
        data, digest = fetch(url, f"sgd/dialogues_{number:03d}.json")
        source.urls.append(url)
        source.pins.append(f"dialogues_{number:03d}.json sha256 {digest}")
        for dialogue in json.loads(data):
            for turn in dialogue["turns"]:
                utterances.append(turn["utterance"].strip())
    source.units = numbered_units("sgd", utterances)
    return source


def android_control() -> Source:
    import pyarrow.parquet as pq

    _, digest = fetch(ANDROID_CONTROL_URL, "android_control/train_0.parquet")
    rows = pq.read_table(CACHE / "android_control/train_0.parquet", columns=["episode_id", "messages"]).to_pylist()
    goals: dict[str, str] = {}
    for row in rows:
        for message in row["messages"]:
            if message["role"] == "instruction" and message["content"].strip():
                goals.setdefault(row["episode_id"], message["content"].strip())
                break
    return Source("android_control",
                  "Apache-2.0 (google-research android_control README); text mirror ckg/AndroidControlParsed-20k is tagged MIT",
                  [ANDROID_CONTROL_URL], [f"sha256 {digest}"], numbered_units("androidcontrol", list(goals.values())),
                  notes=["One goal per episode (the 'instruction' message), first parquet shard only."])


def sample_items(items: list[str], budget: int, rng: random.Random) -> list[str]:
    """Visit the items in random order and keep each item that fits the budget (2 separator bytes each).

    The kept items stay in their original order.
    """
    order = list(range(len(items)))
    rng.shuffle(order)
    chosen: list[int] = []
    total = 0
    for index in order:
        cost = size(items[index]) + 2
        if total + cost <= budget:
            chosen.append(index)
            total += cost
            if budget - total < 64:
                break
    return [items[index] for index in sorted(chosen)]


def take_prefix(items: list[str], budget: int) -> list[str]:
    """Return the longest prefix of the items that fits the budget (2 separator bytes each)."""
    chosen: list[str] = []
    total = 0
    for item in items:
        total += size(item) + 2
        if total > budget:
            break
        chosen.append(item)
    return chosen


def paragraphs(units: list[tuple[str, str]]) -> list[str]:
    return [p for _, text in units for p in text.split("\n\n") if p.strip()]


def build_c(
    b_blocks: list[str], sources: dict[str, Source], b_target: int
) -> tuple[str, dict[str, str], list[str], list[str]]:
    """Fill the kept B books up to the exact size of B with modern prose and write C_pretrain.txt.

    Modern Gutenberg gets PG_SHARE of the fill as whole titles. Common Voice gets CV_SHARE,
    with CV_BLOCK_LINES sentences per document. FineWeb-Edu gets the rest. The function cuts the last
    FineWeb-Edu document at a character boundary and pads it with newlines to the exact size.
    Returns the text of C, its parts, and the FineWeb-Edu documents and Common Voice lines it uses.
    """
    fill = b_target - sum(size(block) for block in b_blocks)
    rng = random.Random(SEED)

    pg_units = list(sources["modern_gutenberg"].units)
    rng.shuffle(pg_units)
    c_pg: list[tuple[str, str]] = []
    pg_bytes = 0
    for stem, text in pg_units:
        block_size = size(doc_block(stem, text))
        if pg_bytes + block_size <= PG_SHARE * fill:
            c_pg.append((stem, text))
            pg_bytes += block_size

    cv_lines = [text.rstrip("\n") for _, text in sources["common_voice"].units]
    rng.shuffle(cv_lines)
    c_cv_lines = take_prefix(cv_lines, int(CV_SHARE * fill))
    c_cv: list[tuple[str, str]] = []
    for start in range(0, len(c_cv_lines), CV_BLOCK_LINES):
        block_text = "\n".join(c_cv_lines[start : start + CV_BLOCK_LINES]) + "\n"
        c_cv.append((f"commonvoice.{start // CV_BLOCK_LINES:04d}", block_text))

    modern_blocks = [doc_block(stem, text) for stem, text in c_pg + c_cv]
    remaining = fill - sum(size(block) for block in modern_blocks)
    c_fw: list[tuple[str, str]] = []
    for stem, text in sources["fineweb_edu"].units:
        block = doc_block(stem, text)
        c_fw.append((stem, text))
        if size(block) >= remaining:
            cut = block.encode("utf-8")[: remaining - 1].decode("utf-8", errors="ignore").rstrip("\n")
            modern_blocks.append(cut + "\n" * (remaining - size(cut)))
            remaining = 0
            break
        modern_blocks.append(block)
        remaining -= size(block)
    if remaining:
        raise SystemExit(f"FineWeb-Edu pool too small for C: {remaining} bytes short")

    c_blocks = b_blocks + modern_blocks
    random.Random(SEED).shuffle(c_blocks)
    c_text = "".join(c_blocks)
    assert size(c_text) == b_target, (size(c_text), b_target)
    (OUT / "C_pretrain.txt").write_text(c_text, encoding="utf-8", newline="\n")
    c_parts = {
        "gutenberg_b_kept": "".join(b_blocks),
        "modern_gutenberg": "".join(doc_block(stem, text) for stem, text in c_pg),
        "common_voice": "".join(doc_block(stem, text) for stem, text in c_cv),
        "fineweb_edu": "".join(doc_block(stem, text) for stem, text in c_fw),
    }
    fw_texts = [text.rstrip("\n") for _, text in c_fw]
    return c_text, c_parts, fw_texts, c_cv_lines


def build_tokenizer(
    examples: list[str], sources: dict[str, Source], fw_texts: list[str], cv_lines: list[str]
) -> tuple[dict[str, str], int]:
    """Sample each part of mix T1 and write tokenizer_T1.txt.

    TOKENIZER_MIX gives the byte budget of each part. FineWeb-Edu and Common Voice come from the text
    of C. Modern Gutenberg comes from all titles, also from the titles that C has no space for.
    Returns the parts in TOKENIZER_MIX order and the number of task examples.
    """
    rng = random.Random(SEED)
    task = sample_items(examples, TOKENIZER_MIX["mobile_actions_train"], rng)
    parts: dict[str, str] = {}
    ab_paragraphs = paragraphs(sources["gutenberg_ab"].units)
    parts["gutenberg_ab"] = "\n\n".join(sample_items(ab_paragraphs, TOKENIZER_MIX["gutenberg_ab"], rng))
    parts["mobile_actions_train"] = "\n\n".join(task)
    parts["fineweb_edu"] = "\n\n".join(take_prefix(fw_texts, TOKENIZER_MIX["fineweb_edu"]))
    pg_paragraphs = paragraphs(sources["modern_gutenberg"].units)
    parts["modern_gutenberg"] = "\n\n".join(sample_items(pg_paragraphs, TOKENIZER_MIX["modern_gutenberg"], rng))
    parts["common_voice"] = "\n".join(take_prefix(cv_lines, TOKENIZER_MIX["common_voice"]))
    for name in ("massive", "sgd", "android_control"):
        lines = [text.rstrip("\n") for _, text in sources[name].units]
        parts[name] = "\n".join(sample_items(lines, TOKENIZER_MIX[name], rng))
    (OUT / "tokenizer_T1.txt").write_text("\n\n".join(parts.values()) + "\n", encoding="utf-8", newline="\n")
    return parts, len(task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gutenberg-dir", type=Path, default=Path("../Assignments/Main/data"),
                        help="folder with raw_a/ and raw_b/ (the original A and B Gutenberg files)")
    parser.add_argument("--old-clean-dir", type=Path, default=None,
                        help="folder with the old corpus_A.txt/corpus_B.txt, to record their sizes (optional)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    examples, held_out, counts = task_examples()
    checker = LeakageChecker(held_out)
    print(f"held-out commands: {len(held_out)}; train examples: {len(examples)}")

    ab, clean_books, b_stems = gutenberg_ab(args.gutenberg_dir, checker)
    modern_pg, pg_licences = modern_gutenberg()
    others = [modern_pg, fineweb_edu(), common_voice(), massive(), sgd(), android_control()]
    for source in others:
        scrub(source, checker)
    sources = {source.name: source for source in [ab] + others}

    b_sizes = {stem: size(clean_books[stem]) for stem in b_stems}
    order = sorted(b_stems)
    random.Random(SEED).shuffle(order)
    target = C_DROP_FRACTION * sum(b_sizes.values())
    dropped_b: list[str] = []
    dropped_bytes = 0
    for stem in order:
        if abs(dropped_bytes + b_sizes[stem] - target) < abs(dropped_bytes - target):
            dropped_b.append(stem)
            dropped_bytes += b_sizes[stem]
    kept_b = [stem for stem in merge_order(b_stems) if stem not in dropped_b]
    b_blocks = [doc_block(f"{stem}.clean", clean_books[stem]) for stem in kept_b]
    b_target = size((OUT / "B_pretrain.txt").read_text(encoding="utf-8"))

    c_text, c_parts, fw_texts, cv_lines = build_c(b_blocks, sources, b_target)
    parts, counts["task"] = build_tokenizer(examples, sources, fw_texts, cv_lines)
    counts["held_out"], counts["examples"] = len(held_out), len(examples)

    for name, text in parts.items():
        if name != "mobile_actions_train":
            assert not checker.drop_leaking_lines(text)[1], f"8-gram leak in tokenizer part {name}"
    assert not checker.drop_leaking_lines(c_text)[1], "8-gram leak in C_pretrain.txt"
    reports: list[Report] = []
    for corpus, texts in (("tokenizer_T1", parts), ("C_pretrain", {**c_parts, "ALL": c_text})):
        for name, text in texts.items():
            if name != "mobile_actions_train":
                reports.append((corpus, name, checker.overlap_report(text.splitlines()), size(text)))

    write_reports(sources, parts, c_parts, reports)
    write_manifest(old_clean_dir=args.old_clean_dir, counts=counts, parts=parts, c_text=c_text, c_parts=c_parts,
                   b_target=b_target, b_sizes=b_sizes, dropped_b=dropped_b, kept_b=kept_b, sources=sources, pg_licences=pg_licences,
                   reports=reports)


def write_reports(
    sources: dict[str, Source], parts: dict[str, str], c_parts: dict[str, str], reports: list[Report]
) -> None:
    """Write leakage_5gram.csv, nfkc_counts.csv, leakage_dropped.txt and spot_check.md.

    Each report is (corpus, part, 5-gram overlap, bytes).
    """
    with (OUT / "leakage_5gram.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["corpus", "part", "bytes", "held_out_commands_sharing_5gram", "lines_sharing_5gram", "top_shared_5grams"])
        for corpus, part, report, nbytes in reports:
            top = "; ".join(f"{gram} ({n})" for gram, n in report.examples)
            writer.writerow([corpus, part, nbytes, report.commands_hit, report.lines_hit, top])
    with (OUT / "nfkc_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "char", "codepoint", "nfkc_would_give", "count"])
        for name, source in sources.items():
            for char, count in source.nfkc.most_common():
                writer.writerow([name, char, f"U+{ord(char):04X}", unicodedata.normalize("NFKC", char), count])
    with (OUT / "leakage_dropped.txt").open("w", encoding="utf-8") as handle:
        for name, source in sources.items():
            for line in source.dropped_lines:
                handle.write(f"[{name}] {line}\n")

    rng = random.Random(SEED)
    spot = ["# Spot check: 10 random lines per source\n"]
    for corpus, texts in (("tokenizer_T1", parts), ("C_pretrain", c_parts)):
        for name, text in texts.items():
            lines = [line for line in text.splitlines() if line.strip() and not line.startswith("<|doc|>")]
            spot.append(f"\n## {corpus} / {name}\n")
            for line in rng.sample(lines, min(10, len(lines))):
                spot.append(f"- {line[:240]}{'…' if len(line) > 240 else ''}")
    spot_text = "\n".join(spot) + "\n"
    (OUT / "spot_check.md").write_text(spot_text, encoding="utf-8")
    print(spot_text)


def write_manifest(
    *, old_clean_dir: Path | None, counts: dict[str, int], parts: dict[str, str], c_text: str, c_parts: dict[str, str],
    b_target: int, b_sizes: dict[str, int], dropped_b: list[str], kept_b: list[str], sources: dict[str, Source],
    pg_licences: dict[int, str], reports: list[Report],
) -> None:
    """Write MANIFEST.md and copy it and the two CSVs to results/corpora/."""
    m = ["# Corpora manifest (ticket 08)\n",
         f"Seed {SEED} for every random choice. Built by `scripts/build_corpora.py`. Files are in `outputs/corpora/` (git-ignored).\n",
         "## Files\n", "| File | Bytes | SHA-256 |", "|---|---|---|"]
    for name in ("tokenizer_T1.txt", "C_pretrain.txt", "B_pretrain.txt", "A_pretrain.txt"):
        path = OUT / name
        m.append(f"| `{name}` | {path.stat().st_size:,} | `{sha256_file(path)}` |")
    for name in ("corpus_A.txt", "corpus_B.txt"):
        if old_clean_dir and (old_clean_dir / name).exists():
            path = old_clean_dir / name
            m.append(f"| old `{name}` (NFKC-cleaned, for reference) | {path.stat().st_size:,} | `{sha256_file(path)}` |")
    m += ["", f"Held-out commands for the leakage check: {counts['held_out']} (validation {counts['validation']} + eval {counts['eval']}). "
          f"Task text: {counts['task']} of {counts['examples']} rendered train examples ({counts['train']} train rows x {len(TARGET_FORMATS)} formats: {', '.join(TARGET_FORMATS)}; prompt v2 without tool list).\n"]

    m += ["## tokenizer_T1.txt parts\n", "| Part | Target bytes | Bytes |", "|---|---|---|"]
    for name, text in parts.items():
        m.append(f"| {name} | {TOKENIZER_MIX[name]:,} | {size(text):,} |")
    m += ["", "Parts are in the order above, joined by a blank line; no `<|doc|>` separators (G08-3). "
          "FineWeb-Edu, modern Gutenberg and Common Voice are taken from the text that is in C.\n"]

    c_size = size(c_text)
    m += ["## C_pretrain.txt parts\n", f"Total {c_size:,} bytes = B_pretrain.txt ({b_target:,}).\n",
          "| Part | Bytes | Share |", "|---|---|---|"]
    for name, text in c_parts.items():
        m.append(f"| {name} | {size(text):,} | {size(text) / c_size:.1%} |")
    b_total = sum(b_sizes.values())
    dropped_bytes = sum(b_sizes[stem] for stem in dropped_b)
    m += ["", f"Dropped B books (whole books, seed {SEED}, target {C_DROP_FRACTION:.0%} of B's book bytes; dropped {dropped_bytes:,} of {b_total:,} = {dropped_bytes / b_total:.1%}):",
          ", ".join(f"{stem} ({b_sizes[stem]:,} B)" for stem in dropped_b), "",
          "Kept B books: " + ", ".join(kept_b), "",
          f"Modern fill shares: modern Gutenberg {PG_SHARE:.0%}, Common Voice {CV_SHARE:.0%}, FineWeb-Edu the rest "
          "(whole documents; the last FineWeb-Edu document is cut so C is exactly B's size). Document order shuffled with the seed.\n"]

    m += ["## Sources\n", "| Source | Licence | URL / location | Revision or hash | 8-gram lines dropped | NFKC would change (chars) |", "|---|---|---|---|---|---|"]
    for name, source in sources.items():
        urls = "<br>".join(source.urls[:3]) + (" … (all below)" if len(source.urls) > 3 else "")
        pins = "<br>".join(source.pins[:3]) + (" … (all below)" if len(source.pins) > 3 else "")
        m.append(f"| {name} | {source.licence} | {urls} | {pins} | {len(source.dropped_lines)} | {sum(source.nfkc.values()):,} |")
    m.append("")
    for name, source in sources.items():
        for note in source.notes:
            m.append(f"- {name}: {note}")
    m += ["", "### Every download and pin\n"]
    for name, source in sources.items():
        m.append(f"- **{name}**")
        m += [f"  - {url}" for url in source.urls]
        m += [f"  - `{pin}`" for pin in source.pins]

    m += ["", "## Modern Gutenberg titles (G08-2)\n", "| PG | Title | Licence basis | In C | SHA-256 |", "|---|---|---|---|---|"]
    in_c = [line.split()[1].removesuffix(".clean") for line in c_parts["modern_gutenberg"].splitlines() if line.startswith("<|doc|> ")]
    for (pg_id, title), pin in zip(MODERN_PG.items(), sources["modern_gutenberg"].pins):
        yes_no = "yes" if f"pg{pg_id}" in in_c else "no"
        m.append(f"| [{pg_id}](https://www.gutenberg.org/ebooks/{pg_id}) | {title} | {pg_licences[pg_id]} | {yes_no} | `{pin.split()[-1]}` |")
    m += ["", "Excluded: " + "; ".join(f"PG {pg_id} {why}" for pg_id, why in EXCLUDED_PG.items()) + ". "
          "Mid-century titles are public domain in the US only; see audit 06 §A1 before sharing anything built from them.\n"]

    m += ["## Leakage (G08-7)\n",
          "Hard fail: any 8-gram (lowercased `[a-z0-9]+` words) shared between a non-task line and a validation or eval command. "
          "Offending lines were dropped before assembly (listed in `leakage_dropped.txt`), and the written files were re-checked: **0 leaking lines**.\n",
          "Report only, 5-grams (`leakage_5gram.csv`):\n",
          "| Corpus | Part | Held-out commands sharing a 5-gram | Lines | Top shared 5-grams |", "|---|---|---|---|---|"]
    for corpus, part, report, _ in reports:
        top = "; ".join(f"{gram} ({n})" for gram, n in report.examples[:3])
        m.append(f"| {corpus} | {part} | {report.commands_hit} | {report.lines_hit} | {top} |")
    m += ["", "## NFKC (G08-5)\n", "No Unicode normalization was applied. Characters NFKC would have changed (`nfkc_counts.csv`):\n",
          "The old `corpus_A.txt`/`corpus_B.txt` were also built with `--ascii_quotes`: they contain no curly quotes, "
          "dashes or `…`. The new files keep them, which is most of the size difference to the old files.\n",
          "| Source | Characters | Top |", "|---|---|---|"]
    for name, source in sources.items():
        top = ", ".join(f"U+{ord(char):04X} {char!r} x{n:,}" for char, n in source.nfkc.most_common(5))
        m.append(f"| {name} | {sum(source.nfkc.values()):,} | {top} |")
    (OUT / "MANIFEST.md").write_text("\n".join(m) + "\n", encoding="utf-8")
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in ("MANIFEST.md", "leakage_5gram.csv", "nfkc_counts.csv"):
        shutil.copyfile(OUT / name, RESULTS / name)
    print("\n".join(m))


if __name__ == "__main__":
    main()
