"""v2 metrics: score lists of predicted tool calls against gold calls.

Ticket 02. ``REAL_TOOLS`` holds the 7 tools of Mobile Actions; any other
tool name is an invented name.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Callable, Literal, Sequence

from babyactionlm.schema import ToolCall

OutputFormat = Literal["json", "dsl", "function"]

REAL_TOOLS = frozenset(
    {
        "create_calendar_event",
        "create_contact",
        "open_wifi_settings",
        "send_email",
        "show_map",
        "turn_off_flashlight",
        "turn_on_flashlight",
    }
)

_SIZE_TAGS = ("single", "multi")

_NAME_PATTERNS: dict[str, re.Pattern[str]] = {
    "json": re.compile(r'"name"\s*:\s*"([^"]*)"'),
    "dsl": re.compile(r"(?<![A-Za-z0-9_])tool=([^;\s]*)"),
    "function": re.compile(r"\b([A-Za-z_]\w*)\s*\("),
}


def _first_tool_name(raw: str, fmt: OutputFormat) -> str | None:
    """Return the first tool name in raw model output, or None if there is none.

    The name comes back as written, so an invented name scores as wrong. The patterns also find
    a name in output that is cut off or starts with junk. The JSON pattern reads only the "name"
    key, because tool names also occur in argument values. The DSL pattern does not match inside
    a longer word such as `mam_tool=`.
    """
    match = _NAME_PATTERNS[fmt].search(raw)
    return match.group(1) if match and match.group(1) else None


def _all_tool_names(raw: str, fmt: OutputFormat) -> list[str]:
    """Return every tool name in raw output, in order.

    Function style writes one call per line, so only the first name on each line counts;
    a bracket inside an argument value ("Cafe (downtown)") is not a call.
    """
    if fmt == "function":
        names = (_first_tool_name(line, fmt) for line in raw.splitlines())
        return [name for name in names if name]
    return [name for name in _NAME_PATTERNS[fmt].findall(raw) if name]


@dataclass(frozen=True)
class EvalRow:
    """One eval row: gold calls, parsed predicted calls, and the raw output they come from.

    `pred` holds what the format parser returns; an unparseable output is a ToolCall with a
    parse error (or an empty list). `tags` are subset labels from the data layer, such as
    "relative_date"; score_rows adds "single" and "multi" itself. `no_eos` is true when the
    output stops without an end-of-sequence token.
    """

    gold: Sequence[ToolCall]
    pred: Sequence[ToolCall]
    raw: str
    fmt: OutputFormat
    no_eos: bool = False
    tags: tuple[str, ...] = ()
    command_visible: bool | None = None


def _rate(count: float, total: float) -> float:
    """Divide count by total, returning 0 when total is 0."""
    return count / total if total else 0.0


def _f1(hits: float, n_pred: float, n_gold: float) -> float:
    """Compute F1 from hit, predicted and gold counts."""
    return _rate(2 * hits, n_pred + n_gold)


def _output_parsed(row: EvalRow) -> bool:
    """Check that the whole output parsed and every call names one of the 7 real tools."""
    return bool(row.pred) and all(c.parsed and c.name in REAL_TOOLS for c in row.pred)


_MISSING = object()


def _arg_hits(gold: ToolCall, pred: ToolCall) -> int:
    """Count predicted arguments whose key and value both match the gold call."""
    return sum(1 for key, value in pred.arguments.items() if gold.arguments.get(key, _MISSING) == value)


def _arg_f1(gold: ToolCall, pred: ToolCall) -> float:
    """Compute per-argument F1 of one call pair (1.0 when both have no arguments)."""
    if not gold.arguments and not pred.arguments:
        return 1.0
    return _f1(_arg_hits(gold, pred), len(pred.arguments), len(gold.arguments))


@dataclass
class _ArgCounts:
    """Pooled argument counts for one tool."""

    hits: int = 0
    n_pred: int = 0
    n_gold: int = 0


def _argument_scores(pairs: Sequence[tuple[ToolCall, ToolCall]]) -> dict[str, float]:
    """Compute argument metrics over matched (tool-correct) call pairs only.

    Micro pools argument counts over all pairs. Macro averages each tool's pooled scores,
    skipping tools that have no arguments at all (the flashlight and wifi tools).
    """
    per_tool: dict[str, _ArgCounts] = {}
    for gold, pred in pairs:
        counts = per_tool.setdefault(str(gold.name), _ArgCounts())
        counts.hits += _arg_hits(gold, pred)
        counts.n_pred += len(pred.arguments)
        counts.n_gold += len(gold.arguments)
    hits = sum(c.hits for c in per_tool.values())
    n_pred = sum(c.n_pred for c in per_tool.values())
    n_gold = sum(c.n_gold for c in per_tool.values())
    with_args = [c for c in per_tool.values() if c.n_pred + c.n_gold]

    def macro(score: Any) -> float:
        return _rate(sum(score(c) for c in with_args), len(with_args))

    return {
        "arg_exact_match": _rate(sum(g.arguments == p.arguments for g, p in pairs), len(pairs)),
        "n_pred_args": n_pred,
        "n_gold_args": n_gold,
        "arg_precision_micro": _rate(hits, n_pred),
        "arg_recall_micro": _rate(hits, n_gold),
        "arg_f1_micro": _f1(hits, n_pred, n_gold),
        "arg_precision_macro": macro(lambda c: _rate(c.hits, c.n_pred)),
        "arg_recall_macro": macro(lambda c: _rate(c.hits, c.n_gold)),
        "arg_f1_macro": macro(lambda c: _f1(c.hits, c.n_pred, c.n_gold)),
    }


def _lenient_value(key: str, value: Any) -> Any:
    """Normalise one argument value for the lenient comparison.

    Trim and collapse whitespace and ignore case; keep only digits and a leading "+" in
    phone numbers; compare datetimes as parsed values to the minute. Non-strings are kept.
    """
    if not isinstance(value, str):
        return value
    text = " ".join(value.split()).casefold()
    if "phone" in key:
        digits = re.sub(r"\D", "", text)
        return f"+{digits}" if text.startswith("+") else digits
    if key == "datetime":
        try:
            return datetime.fromisoformat(text.upper()).strftime("%Y-%m-%dT%H:%M")
        except ValueError:
            return text
    return text


def _lenient(call: ToolCall) -> ToolCall:
    """Return a copy of the call with every argument value normalised for lenient matching."""
    arguments = {key: _lenient_value(key, value) for key, value in call.arguments.items()}
    return replace(call, arguments=arguments)


def _match_calls(gold: Sequence[ToolCall], pred: Sequence[ToolCall]) -> list[tuple[ToolCall, ToolCall]]:
    """Pair each gold call with a parsed predicted call of the same tool name.

    Gold tool names are unique within a row, so name matching is unambiguous on the gold
    side. When the model repeats a tool, the copy with the best argument F1 is kept; the
    other copies stay unmatched and count as false positives.
    """
    unused = list(pred)
    pairs = []
    for g in gold:
        candidates = [p for p in unused if p.name == g.name]
        if not candidates:
            continue
        best = max(candidates, key=lambda p: _arg_f1(g, p))
        unused.remove(best)
        pairs.append((g, best))
    return pairs


@dataclass(frozen=True)
class _RowResult:
    """Per-row intermediate results shared by the summary and the breakdowns."""

    row: EvalRow
    first_name: str | None
    pred_calls: list[ToolCall]
    pairs: list[tuple[ToolCall, ToolCall]]
    lenient_pairs: list[tuple[ToolCall, ToolCall]]
    exact: bool
    exact_lenient: bool

    @property
    def gold_names(self) -> list[str]:
        """Return the gold tool names of this row."""
        return [str(g.name) for g in self.row.gold]


def _all_exact(pairs: Sequence[tuple[ToolCall, ToolCall]], n_gold: int, n_pred: int) -> bool:
    """Check that all gold calls matched exactly, with no extra or broken predicted call."""
    hits = sum(g.arguments == p.arguments for g, p in pairs)
    return hits == n_gold == n_pred


def _row_result(row: EvalRow) -> _RowResult:
    """Extract the first tool name, match predicted calls to gold calls and judge exact call for one row.

    Exact call counts all predicted calls, also the broken ones, so a cut-off call breaks it.
    """
    pred_calls = [p for p in row.pred if p.parsed]
    pairs = _match_calls(row.gold, pred_calls)
    lenient_pairs = [(_lenient(g), _lenient(p)) for g, p in pairs]
    return _RowResult(
        row=row,
        first_name=_first_tool_name(row.raw, row.fmt),
        pred_calls=pred_calls,
        pairs=pairs,
        lenient_pairs=lenient_pairs,
        exact=_all_exact(pairs, len(row.gold), len(row.pred)),
        exact_lenient=_all_exact(lenient_pairs, len(row.gold), len(row.pred)),
    )


def _per_tool(results: Sequence[_RowResult]) -> dict[str, dict[str, Any]]:
    """Compute metrics per gold tool, counted over gold calls of that tool."""
    tools: dict[str, Counter[str]] = {}
    for r in results:
        exact_by_name = {str(g.name): g.arguments == p.arguments for g, p in r.pairs}
        for name in r.gold_names:
            counts = tools.setdefault(name, Counter())
            counts["n"] += 1
            counts["found"] += name in exact_by_name
            counts["exact"] += exact_by_name.get(name, False)
    return {
        tool: {
            "n_gold_calls": c["n"],
            "tool_recall": _rate(c["found"], c["n"]),
            "call_recall": _rate(c["exact"], c["n"]),
            "n_matched_calls": c["found"],
            "arg_exact_match": _rate(c["exact"], c["found"]),
        }
        for tool, c in sorted(tools.items())
    }


def _summarize(results: Sequence[_RowResult]) -> dict[str, Any]:
    """Compute the flat summary metrics for a set of rows, with macro averages over tools.

    Call precision counts only parsed predicted calls, because a cut-off call has no tool to judge.
    """
    n = len(results)
    rows = [r.row for r in results]
    matched = [pair for r in results for pair in r.pairs]
    matched_lenient = [pair for r in results for pair in r.lenient_pairs]
    n_gold = sum(len(row.gold) for row in rows)
    n_pred = sum(len(r.pred_calls) for r in results)
    exact_calls = sum(g.arguments == p.arguments for g, p in matched)

    name_hits = name_pred = 0
    for r in results:
        names = Counter(_all_tool_names(r.row.raw, r.row.fmt))
        name_hits += sum((names & Counter(r.gold_names)).values())
        name_pred += sum(names.values())

    per_tool = _per_tool(results)
    summary: dict[str, Any] = {
        "n": n,
        "tool_accuracy": _rate(sum(r.first_name in r.gold_names for r in results), n),
        "parse_rate": _rate(sum(_output_parsed(row) for row in rows), n),
        "invented_tool_rate": _rate(
            sum(r.first_name is not None and r.first_name not in REAL_TOOLS for r in results), n
        ),
        "tool_name_precision": _rate(name_hits, name_pred),
        "tool_name_recall": _rate(name_hits, n_gold),
        "exact_call": _rate(sum(r.exact for r in results), n),
        "n_gold_calls": n_gold,
        "n_pred_calls": n_pred,
        "call_precision": _rate(exact_calls, n_pred),
        "call_recall": _rate(exact_calls, n_gold),
        "call_f1": _f1(exact_calls, n_pred, n_gold),
        "macro_tool_recall": _rate(sum(t["tool_recall"] for t in per_tool.values()), len(per_tool)),
        "macro_call_recall": _rate(sum(t["call_recall"] for t in per_tool.values()), len(per_tool)),
        "n_matched_calls": len(matched),
        **_argument_scores(matched),
        "exact_call_lenient": _rate(sum(r.exact_lenient for r in results), n),
        **{f"{key}_lenient": value for key, value in _argument_scores(matched_lenient).items()},
        "no_eos_rate": _rate(sum(row.no_eos for row in rows), n),
    }
    reported = [row.command_visible for row in rows if row.command_visible is not None]
    if reported:
        summary["command_cut_rate"] = _rate(sum(not visible for visible in reported), len(reported))
    return summary


def _confusion(results: Sequence[_RowResult]) -> dict[str, dict[str, int]]:
    """Count gold tool -> first predicted tool name, on single-call rows only.

    Multi-call rows have no single gold tool to put on the axis, so they are left out.
    Names outside the 7 real tools go to "<invented>"; no name at all goes to "<none>".
    """
    confusion: dict[str, Counter[str]] = {}
    for r in results:
        if len(r.gold_names) != 1:
            continue
        name = r.first_name
        bucket = "<none>" if name is None else name if name in REAL_TOOLS else "<invented>"
        confusion.setdefault(r.gold_names[0], Counter())[bucket] += 1
    return {gold: dict(counts) for gold, counts in confusion.items()}


def tokenizer_ceiling_rows(
    golds: Sequence[Sequence[ToolCall]],
    targets: Sequence[str],
    round_trip: Callable[[str], str],
    parse: Callable[[str], Sequence[ToolCall]],
    fmt: OutputFormat,
) -> list[EvalRow]:
    """Build the rows of an oracle that emits each gold target through a lossy tokenizer.

    Each target goes through ``round_trip`` (the tokenizer's encode, then decode) and is
    parsed like a model output. Scored like a real model, these rows give the tokenizer
    ceiling: the best exact call a model can reach when it can only emit what the
    tokenizer decodes.
    """
    texts = [round_trip(target) for target in targets]
    return [
        EvalRow(gold=list(calls), pred=list(parse(text)), raw=text, fmt=fmt)
        for calls, text in zip(golds, texts, strict=True)
    ]


def exact_by_row(rows: Sequence[EvalRow], lenient: bool = False) -> list[bool]:
    """Return the exact-call verdict of each row, in order (the per-row form of `exact_call`).

    Paired tests need one 0/1 value per eval row, not the summary rate.
    """
    results = [_row_result(row) for row in rows]
    return [r.exact_lenient if lenient else r.exact for r in results]


def score_rows(rows: Sequence[EvalRow]) -> dict[str, Any]:
    """Score eval rows.

    Returns a dict with:
    - "summary": flat metrics over all rows, including macro averages over tools;
    - "per_tool": metrics per gold tool;
    - "by_tag": a summary per tag. "single"/"multi" come from the gold call count; other
      tags (such as "relative_date") come from `EvalRow.tags`;
    - "confusion": gold tool -> first predicted name counts, single-call rows only.
    """
    results = [_row_result(row) for row in rows]
    tagged: dict[str, list[_RowResult]] = {}
    for r in results:
        reserved = set(r.row.tags) & set(_SIZE_TAGS)
        if reserved:
            raise ValueError(f"tags {sorted(reserved)} are reserved: score_rows adds them itself")
        size_tag = "single" if len(r.row.gold) == 1 else "multi"
        for tag in (size_tag, *r.row.tags):
            tagged.setdefault(tag, []).append(r)
    return {
        "summary": _summarize(results),
        "per_tool": _per_tool(results),
        "by_tag": {tag: _summarize(group) for tag, group in sorted(tagged.items())},
        "confusion": _confusion(results),
    }
