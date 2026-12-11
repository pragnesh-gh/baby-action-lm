"""Text cleaning and leakage checks for the tokenizer and C pretraining corpora (ticket 08).

Interface: ``clean_text``, ``nfkc_changes``, ``words`` and ``LeakageChecker``.
The cleaning does no Unicode normalization. It never folds a character, not by NFKC and not
the non-breaking space or full-width forms: the byte-level tokenizer must see the text as it is.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

_RULE_LINE = re.compile(r"^\s*[*~_=#\-–—]+\s*$")
_PICTURE_LINE = re.compile(r"^\s*\[.*?(illustration|image|plate).*?\]\s*$", re.I)
# I do not use \s here: \s also matches the non-breaking space, and the cleaning must keep it.
_ASCII_SPACE = re.compile(r"[ \t\r\n\f\v]+")
_PG_START = re.compile(r"\*\*\*\s*START OF (THIS|THE) PROJECT GUTENBERG", re.I)
_PG_END = re.compile(r"\*\*\*\s*END OF (THIS|THE) PROJECT GUTENBERG", re.I)
_WORD = re.compile(r"[a-z0-9]+")
_FAIL_N = 8
_REPORT_N = 5


def clean_text(raw: str) -> str:
    """Remove the PG header and licence, junk lines and control characters. Then join each paragraph into one line.

    Junk lines are rules of symbols ("***", "-----") and picture placeholders ("[Illustration]").
    A blank line separates the paragraphs, and the text ends with a newline. A word with a hyphen
    at the line end is joined again; a "--" dash stays.
    """
    start = _PG_START.search(raw)
    end = _PG_END.search(raw)
    if start and end and end.start() > start.end():
        body_start = raw.find("\n", start.end())
        raw = raw[start.end() if body_start == -1 else body_start + 1 : end.start()]

    paragraphs: list[str] = []
    current = ""
    for line in raw.splitlines() + [""]:
        if _RULE_LINE.match(line) or _PICTURE_LINE.match(line):
            continue
        line = "".join(ch for ch in line if ch == "\t" or unicodedata.category(ch)[0] != "C").strip()
        if not line:
            current = _ASCII_SPACE.sub(" ", current).strip()
            if current:
                paragraphs.append(current)
            current = ""
        elif current.endswith("-") and not current.endswith("--"):
            current = current[:-1] + line
        elif current:
            current = current + " " + line
        else:
            current = line
    return "\n\n".join(paragraphs) + "\n"


def nfkc_changes(text: str) -> dict[str, int]:
    """Count the characters that NFKC would rewrite. This is a report only: the text does not change.

    The count checks one code point at a time, so it does not count a combining sequence that
    NFKC would compose. The count is an estimate.
    """
    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isascii() and unicodedata.normalize("NFKC", ch) != ch:
            counts[ch] = counts.get(ch, 0) + 1
    return counts


def words(text: str) -> list[str]:
    """Return the lowercase ``[a-z0-9]+`` words of the text.

    Punctuation splits words, so "email," and "email" match, and ``a.b@x.com`` gives four words.
    This finds more overlaps than a split on whitespace.
    """
    return _WORD.findall(text.lower())


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = words(text)
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass(frozen=True)
class OverlapReport:
    """The 5-gram overlap of some lines with the held-out commands. This is a report only.

    ``commands_hit`` counts the commands, and ``lines_hit`` the lines, that share at least one
    5-gram. ``examples`` holds the 5 most shared 5-grams, each with the number of commands that contain it.
    """

    commands_hit: int
    lines_hit: int
    examples: list[tuple[str, int]]


class LeakageChecker:
    """Check corpus text against the held-out (validation and eval) commands.

    A line that shares an 8-gram with a command leaks and must be dropped. 5-gram overlaps
    are only reported. The checker checks each line separately.
    """

    def __init__(self, commands: list[str]) -> None:
        self._fail_grams: set[tuple[str, ...]] = set()
        self._report_grams: dict[tuple[str, ...], set[int]] = {}
        for index, command in enumerate(commands):
            self._fail_grams |= _ngrams(command, _FAIL_N)
            for gram in _ngrams(command, _REPORT_N):
                self._report_grams.setdefault(gram, set()).add(index)

    def drop_leaking_lines(self, text: str) -> tuple[str, list[str]]:
        """Return the text without the lines that share an 8-gram with a command, and those lines."""
        kept: list[str] = []
        dropped: list[str] = []
        for line in text.splitlines(keepends=True):
            if self._fail_grams.isdisjoint(_ngrams(line, _FAIL_N)):
                kept.append(line)
            else:
                dropped.append(line.rstrip("\r\n"))
        return "".join(kept), dropped

    def overlap_report(self, lines: Iterable[str]) -> OverlapReport:
        """Count the commands and lines sharing a 5-gram; never drops anything."""
        commands_hit: set[int] = set()
        shared: set[tuple[str, ...]] = set()
        lines_hit = 0
        for line in lines:
            hits = _ngrams(line, _REPORT_N) & self._report_grams.keys()
            if hits:
                lines_hit += 1
                shared |= hits
                for gram in hits:
                    commands_hit |= self._report_grams[gram]
        ranked = sorted(shared, key=lambda gram: (-len(self._report_grams[gram]), gram))
        examples = [(" ".join(gram), len(self._report_grams[gram])) for gram in ranked[:5]]
        return OverlapReport(len(commands_hit), lines_hit, examples)
