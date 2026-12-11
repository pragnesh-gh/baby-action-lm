"""Build every v2 table, figure and statistical test from the raw eval outputs.

Ticket 16. Run `python -m babyactionlm.make_results` from the repo root.
This module writes all of `results/v2/`; nobody types a number by hand.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from babyactionlm import evaluate_v2, functiongemma, report_figures, results_figures
from babyactionlm.evaluate_v2 import OutputReader
from babyactionlm.files import read_jsonl, write_csv
from babyactionlm.metrics_v2 import REAL_TOOLS, EvalRow, exact_by_row
from babyactionlm.stats import mcnemar, two_level_bootstrap

__all__ = ["build_results", "main", "is_clear", "Model"]

ModelKey = tuple[str, str]

FORMATS = ("json_v2", "func_v1")
FORMAT_LABELS = {"json_v2": "JSON", "func_v1": "function", "native": "native"}
CKPTS = ("best", "last")
SEEDS = (1, 2, 3)
FUNCTIONGEMMA = ("functiongemma", "native")
FAMILY_LABELS = {
    "oldA512": "old A @512", "oldB512": "old B @512",
    "newA": "new A", "newB": "new B", "newC": "new C",
    "random": "random-init", "newB-tools": "new B + tool list",
    "lowdata-newB": "new B, 1k rows", "lowdata-random": "random-init, 1k rows",
    "functiongemma": "FunctionGemma 270M",
}
METRICS = ("tool_accuracy", "parse_rate", "exact_call", "exact_call_lenient",
           "call_f1", "arg_f1_micro", "macro_call_recall", "no_eos_rate")
SUBSETS = ("single", "multi", "relative_only_date")
TOOLS = tuple(sorted(REAL_TOOLS))
NEW_FAMILIES = ("newA", "newB", "newC")
HEADLINE_RUN = "newB-func_v1-s1"
BUCKETS = ("exact", "wrong_args", "wrong_tool", "unparsed")
EXAMPLES_PER_BUCKET = 2
EXAMPLE_SEED = 0

_RUN_NAME = re.compile(r"^(?P<family>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*?)-(?P<fmt>json_v2|func_v1)-s(?P<seed>\d+)$")


def _parse_run_name(name: str) -> tuple[str, str, int] | None:
    """Return (family, format, seed) of a grid run name, or None for other names.

    Example: `newB-tools-func_v1-s1` -> ("newB-tools", "func_v1", 1).
    """
    match = _RUN_NAME.match(name)
    if not match:
        return None
    return match["family"], match["fmt"], int(match["seed"])


@dataclass
class Checkpoint:
    """One evaluated checkpoint: its metrics.json and its prediction records, sorted by row id."""

    metrics: dict[str, Any]
    records: list[dict[str, Any]]
    fmt: str | OutputReader

    @cached_property
    def rows(self) -> list[EvalRow]:
        """Return the records as EvalRows; this parses the raw outputs again."""
        return [evaluate_v2.eval_row(record, self.fmt) for record in self.records]

    @property
    def ids(self) -> list[str]:
        """Row ids in order."""
        return [record["id"] for record in self.records]

    def exact(self, lenient: bool = False) -> np.ndarray:
        """Per-row exact-call verdicts as 0/1."""
        return np.asarray(exact_by_row(self.rows, lenient=lenient), dtype=float)


@dataclass
class Model:
    """All seeds of one family x format; `ckpts[seed][ckpt]`. FunctionGemma has one seed, 0."""

    key: ModelKey
    ckpts: dict[int, dict[str, Checkpoint]] = field(default_factory=dict)
    val_loss: dict[int, list[float]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Display name of the family."""
        return FAMILY_LABELS.get(self.key[0], self.key[0])

    @property
    def format_label(self) -> str:
        """Display name of the format."""
        return FORMAT_LABELS[self.key[1]]

    @property
    def seeds(self) -> list[int]:
        """Seeds in order."""
        return sorted(self.ckpts)

    @property
    def ids(self) -> list[str]:
        """Return the eval row ids that all checkpoints of this model use."""
        return self.ckpts[self.seeds[0]]["best"].ids

    def first_metrics(self) -> dict[str, Any]:
        """Return metrics.json of the first seed (best checkpoint), for counts that all seeds share."""
        return self.ckpts[self.seeds[0]]["best"].metrics

    def metric(self, ckpt: str, *path: str, default: float | None = None) -> list[float]:
        """Return one value per seed from metrics.json at `path`; a missing key gives `default`, if set."""
        values = []
        for seed in self.seeds:
            node: Any = self.ckpts[seed][ckpt].metrics
            for key in path:
                if default is not None and key not in node:
                    node = default
                    break
                node = node[key]
            values.append(float(node))
        return values

    def scores(self, seeds: Sequence[int], ids: Sequence[str], lenient: bool) -> np.ndarray:
        """Return the (seeds x rows) exact-call matrix of the best checkpoint, on `ids` in that order.

        An empty `seeds` (a same-seed comparison with no shared seed) gives all seeds of the model.
        """
        position = {row_id: i for i, row_id in enumerate(self.ids)}
        columns = [position[row_id] for row_id in ids]
        return np.stack([self.ckpts[seed]["best"].exact(lenient) for seed in seeds or self.seeds])[:, columns]


def _checkpoint(directory: Path, fmt: str | OutputReader) -> Checkpoint:
    """Load metrics.json and predictions.jsonl from one eval output directory.

    The records are sorted by row id, so the rows of all checkpoints align.
    """
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    records = sorted(read_jsonl(directory / "predictions.jsonl"), key=lambda record: record["id"])
    return Checkpoint(metrics, records, fmt)


def _load_models(eval_root: Path, runs_root: Path, functiongemma_dir: Path | None) -> dict[ModelKey, Model]:
    """Load every grid run with a best and a last eval, plus FunctionGemma, grouped by family x format.

    It skips directories that are not grid runs (sweep, smoke). It raises ValueError if the seeds
    or checkpoints of one model cover different eval rows.
    """
    models: dict[ModelKey, Model] = {}
    for run_dir in sorted(eval_root.iterdir()):
        parsed = _parse_run_name(run_dir.name)
        if parsed is None:
            continue
        if not all((run_dir / ckpt / "eval" / "metrics.json").is_file() for ckpt in CKPTS):
            continue
        family, fmt, seed = parsed
        model = models.setdefault((family, fmt), Model((family, fmt)))
        model.ckpts[seed] = {ckpt: _checkpoint(run_dir / ckpt / "eval", fmt) for ckpt in CKPTS}
        selection = json.loads((runs_root / run_dir.name / "selection.json").read_text(encoding="utf-8"))
        losses = selection["val_loss_by_epoch"]
        model.val_loss[seed] = [losses[epoch] for epoch in sorted(losses)]
    if functiongemma_dir is not None:
        zero_shot = _checkpoint(functiongemma_dir, functiongemma.NATIVE_OUTPUT)
        models[FUNCTIONGEMMA] = Model(FUNCTIONGEMMA, {0: {"best": zero_shot, "last": zero_shot}})
    for model in models.values():
        if len({tuple(c.ids) for seed in model.ckpts.values() for c in seed.values()}) > 1:
            raise ValueError(f"{model.key}: seeds or checkpoints cover different eval rows; rerun the stale evals")
    return models


def _ordered(models: Mapping[ModelKey, Model], families: Sequence[str] | None = None) -> list[Model]:
    """Return the models in report order (family, then format), optionally only some families.

    The key order of FAMILY_LABELS is the report order.
    """
    order = list(FAMILY_LABELS)
    keys = [k for k in models if families is None or k[0] in families]
    keys.sort(key=lambda k: (order.index(k[0]) if k[0] in order else len(order), k[1]))
    return [models[k] for k in keys]


class Tex(str):
    """A table cell that is already LaTeX: written as is, not escaped."""


_TEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}",
}


def _escape(text: str) -> str:
    """Escape LaTeX special characters in plain text."""
    return "".join(_TEX_ESCAPES.get(char, char) for char in text)


def _tex_cell(value: Any) -> str:
    """Format one LaTeX cell: floats to 3 digits, None as a dash, text escaped."""
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, (Tex, int)):
        return str(value)
    return _escape(str(value))


def _mean_std(mean: float, std: float | None) -> Tex:
    """`mean ± std` as a LaTeX cell; just the mean when there is one seed."""
    if std is None:
        return Tex(f"{mean:.3f}")
    return Tex(f"{mean:.3f} $\\pm$ {std:.3f}")


def _write_table(
    out_dir: Path,
    name: str,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    tex_rows: Sequence[Mapping[str, Any]],
    tex_columns: Sequence[tuple[str, str]],
    note: str | None = None,
) -> None:
    """Write `tables/<name>.csv` and `tables/<name>.tex`; `tex_columns` are (key, header) pairs.

    The CSV keeps full precision and writes None as empty. The LaTeX table uses booktabs rules.
    """
    tables = out_dir / "tables"
    write_csv(tables / f"{name}.csv", rows, columns, extrasaction="ignore")

    align = ""
    for key, _ in tex_columns:
        is_text = any(isinstance(row.get(key), str) and not isinstance(row.get(key), Tex) for row in tex_rows)
        align += "l" if is_text else "r"
    header_line = " & ".join(_escape(header) for _, header in tex_columns) + r" \\"
    lines = [f"\\begin{{tabular}}{{{align}}}", r"\toprule", header_line, r"\midrule"]
    for row in tex_rows:
        lines.append(" & ".join(_tex_cell(row.get(key)) for key, _ in tex_columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(f"\\par\\smallskip{{\\footnotesize {_escape(note)}}}")
    (tables / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _seed_stats(values: Sequence[float], metric: str) -> dict[str, Any]:
    """Mean, sample std (None for one seed), min and max over seeds, keyed `<metric>_<stat>`."""
    std = statistics.stdev(values) if len(values) > 1 else None
    return {
        f"{metric}_mean": statistics.fmean(values),
        f"{metric}_std": std,
        f"{metric}_min": min(values),
        f"{metric}_max": max(values),
    }


def _stat_columns(metric: str) -> list[str]:
    """CSV columns for one metric's seed statistics."""
    return [f"{metric}_mean", f"{metric}_std", f"{metric}_min", f"{metric}_max"]


def _model_cells(model: Model) -> dict[str, Any]:
    """Identifying cells of a model: raw keys for the CSV, display names for the LaTeX."""
    family, fmt = model.key
    return {"family": family, "format": fmt, "model": model.label, "format_label": model.format_label}


MODEL_TEX_COLUMNS = [("model", "Model"), ("format_label", "Format")]


MAIN_TEX = [
    ("tool_accuracy", "best", "Tool acc."),
    ("exact_call", "best", "Exact call (best)"),
    ("exact_call", "last", "Exact call (last)"),
    ("exact_call_lenient", "best", "Lenient exact"),
    ("call_f1", "best", "Call F1"),
]


def _main_table(models: Mapping[ModelKey, Model], out_dir: Path) -> None:
    """Write the mean, std, min and max over seeds of the headline metrics, best and last checkpoint.

    FunctionGemma has one eval, so it fills both the best and the last column.
    """
    rows, tex_rows = [], []
    for model in _ordered(models):
        is_zero_shot = model.key == FUNCTIONGEMMA
        by_ckpt = {}
        for ckpt in ("best",) if is_zero_shot else CKPTS:
            row = _model_cells(model)
            row["ckpt"] = "zero_shot" if is_zero_shot else ckpt
            row["n_seeds"] = len(model.seeds)
            for metric in METRICS:
                row.update(_seed_stats(model.metric(ckpt, "summary", metric), metric))
            rows.append(row)
            by_ckpt[ckpt] = row
        by_ckpt.setdefault("last", by_ckpt["best"])
        tex_row = _model_cells(model)
        tex_row["seeds"] = len(model.seeds)
        for metric, ckpt, header in MAIN_TEX:
            tex_row[header] = _mean_std(by_ckpt[ckpt][f"{metric}_mean"], by_ckpt[ckpt][f"{metric}_std"])
        tex_rows.append(tex_row)
    columns = ["family", "format", "ckpt", "n_seeds"]
    for metric in METRICS:
        columns += _stat_columns(metric)
    tex_columns = MODEL_TEX_COLUMNS + [("seeds", "Seeds")] + [(header, header) for _, _, header in MAIN_TEX]
    _write_table(out_dir, "main", rows, columns, tex_rows, tex_columns)


def _per_tool_table(models: Mapping[ModelKey, Model], out_dir: Path) -> None:
    """Call recall per gold tool (best checkpoint) and the macro average over tools."""
    rows, tex_rows = [], []
    for model in _ordered(models):
        tex_row = _model_cells(model)
        for tool in (*TOOLS, "macro"):
            if tool == "macro":
                recall = model.metric("best", "summary", "macro_call_recall")
                n_gold = None
            else:
                recall = model.metric("best", "per_tool", tool, "call_recall", default=0.0)
                n_gold = model.first_metrics()["per_tool"].get(tool, {}).get("n_gold_calls")
            cells = {"tool": tool, "n_gold_calls": n_gold}
            rows.append(_model_cells(model) | cells | _seed_stats(recall, "call_recall"))
            tex_row[tool] = statistics.fmean(recall)
        tex_rows.append(tex_row)
    columns = ["family", "format", "tool", "n_gold_calls", *_stat_columns("call_recall")]
    tex_columns = MODEL_TEX_COLUMNS + [(tool, tool.replace("_", " ")) for tool in TOOLS] + [("macro", "Macro")]
    _write_table(out_dir, "per_tool", rows, columns, tex_rows, tex_columns)


def _subsets_table(models: Mapping[ModelKey, Model], out_dir: Path) -> None:
    """Exact call on single-call rows, multi-call rows and relative-only date rows (best checkpoint)."""
    rows, tex_rows = [], []
    sizes: dict[str, int] = {}
    for model in _ordered(models):
        tex_row = _model_cells(model)
        for subset in SUBSETS:
            exact = model.metric("best", "by_tag", subset, "exact_call", default=0.0)
            tool_acc = model.metric("best", "by_tag", subset, "tool_accuracy", default=0.0)
            sizes[subset] = model.first_metrics()["by_tag"].get(subset, {}).get("n", 0)
            row = _model_cells(model) | {"subset": subset, "n": sizes[subset]} | _seed_stats(exact, "exact_call")
            row["tool_accuracy_mean"] = statistics.fmean(tool_acc)
            rows.append(row)
            tex_row[subset] = _mean_std(row["exact_call_mean"], row["exact_call_std"])
        tex_rows.append(tex_row)
    columns = ["family", "format", "subset", "n", *_stat_columns("exact_call"), "tool_accuracy_mean"]
    names = {"single": "Single call", "multi": "Multi call", "relative_only_date": "Relative date"}
    tex_columns = MODEL_TEX_COLUMNS + [(s, f"{names[s]} (n={sizes.get(s, 0)})") for s in SUBSETS]
    _write_table(out_dir, "subsets", rows, columns, tex_rows, tex_columns)


LADDER_NOTE = (
    "Tokenizer ceiling: exact call of an oracle that emits every gold target perfectly, after the "
    "model's tokenizer encode/decode round trip. The old tokenizer lowercases text and drops @ and +, "
    "so old models cannot exceed it whatever they learn; lenient exact call ignores case and phone "
    "punctuation. Old @128 rows come from the ticket 03 re-measurement (one model each). "
    "Fine-tuned rows: best checkpoint, mean over seeds."
)
LADDER_RUNGS = {
    "oldA512": "old @512", "oldB512": "old @512",
    "newA": "new tokenizer", "newB": "new tokenizer", "newC": "new tokenizer, mixed data",
    "random": "no pretraining", "functiongemma": "zero-shot, 270M",
}
LADDER_COLUMNS = [
    ("rung", "Rung"), ("model", "Model"), ("format", "Format"), ("n_seeds", "Seeds"),
    ("tool_accuracy", "Tool acc."), ("exact_call", "Exact call"),
    ("exact_call_lenient", "Lenient exact"), ("ceiling_exact", "Tokenizer ceiling"),
]


def _remeasure_eval_rows(remeasure_csv: Path) -> list[dict[str, str]]:
    """Return the eval-split rows of the old-model re-measurement CSV (main and reference tables)."""
    with remeasure_csv.open(encoding="utf-8", newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["eval_set"] == "eval" and r["table"] in ("main", "reference")]


def _float(value: str | None) -> float | None:
    """CSV cell to float; empty is None."""
    return float(value) if value not in (None, "") else None


def _ladder_table(
    models: Mapping[ModelKey, Model], out_dir: Path, remeasure_csv: Path | None, tokenizer_report: Path | None
) -> None:
    """Write the ladder: old @128, old @512, new A/B, new C, then random-init, FunctionGemma, floors.

    Strict exact call sits beside lenient exact call and the tokenizer's exact-match ceiling.
    The old tokenizer cannot write about 85% of the gold targets back, whatever the model does.
    The table skips the re-measured FunctionGemma rows, because the zero-shot rerun replaces them.
    """
    rows: list[dict[str, Any]] = []
    floors: list[dict[str, Any]] = []
    remeasured = _remeasure_eval_rows(remeasure_csv) if remeasure_csv is not None else []
    for r in remeasured:
        name = r["model"]
        if name.startswith("functiongemma"):
            continue
        scores = {
            "tool_accuracy": _float(r["v2_tool_accuracy"]),
            "exact_call": _float(r["v2_exact_call"]),
            "exact_call_lenient": _float(r["v2_exact_call_lenient"]),
            "ceiling_exact": _float(r["ceiling_v2_exact"]),
        }
        if r["table"] == "main":
            label = f"old {'A' if 'babyA' in name else 'B'} ({'v1.5' if name.startswith('v15') else 'v1'})"
            fmt = "key=value (v1.5)" if "-dsl-" in name else "JSON (v1)"
            rows.append({"rung": "old @128", "model": label, "format": fmt, "n_seeds": 1, **scores})
        else:
            floors.append({"rung": "floor", "model": name, "format": "", "n_seeds": None, **scores})
    ceilings: dict[str, dict[str, float]] = {}
    if tokenizer_report is not None:
        report = json.loads(tokenizer_report.read_text(encoding="utf-8"))
        ceilings["old"] = report["tokenizers"]["old"]["exact_match_ceiling"]
        ceilings["new"] = report["tokenizers"][report["chosen"]]["exact_match_ceiling"]
    for model in _ordered(models, list(LADDER_RUNGS)):
        family, fmt = model.key
        tokenizer = "old" if family.startswith("old") else "new"
        row = {
            "rung": LADDER_RUNGS[family],
            "model": model.label,
            "format": model.format_label,
            "n_seeds": len(model.seeds),
        }
        for metric in ("tool_accuracy", "exact_call", "exact_call_lenient"):
            row[metric] = statistics.fmean(model.metric("best", "summary", metric))
        row["ceiling_exact"] = None if model.key == FUNCTIONGEMMA else ceilings.get(tokenizer, {}).get(f"eval/{fmt}")
        rows.append(row)
    rows += floors
    _write_table(out_dir, "ladder", rows, [key for key, _ in LADDER_COLUMNS], rows, LADDER_COLUMNS, note=LADDER_NOTE)


def _tokenizer_table(tokenizer_report: Path, out_dir: Path) -> None:
    """Write the tokenizer comparison table from the tokenizer report.json."""
    report = json.loads(tokenizer_report.read_text(encoding="utf-8"))
    rows = []
    for name, t in report["tokenizers"].items():
        rows.append({
            "tokenizer": name,
            "chosen": name == report["chosen"],
            "vocab_size": t["vocab_size"],
            "gate_passed": t["gate"]["passed"],
            "argument_value_round_trip": t["gate"]["argument_value_round_trip"],
            "tokens_per_char_command": t["tokens_per_char"]["command"],
            "tokens_per_char_json_v2": t["tokens_per_char"]["json_v2"],
            "tokens_per_char_func_v1": t["tokens_per_char"]["func_v1"],
            "ceiling_eval_json_v2": t["exact_match_ceiling"]["eval/json_v2"],
            "ceiling_eval_func_v1": t["exact_match_ceiling"]["eval/func_v1"],
        })
    tex_columns = [
        ("tokenizer", "Tokenizer"), ("vocab_size", "Vocab"), ("gate_passed", "Gate"),
        ("argument_value_round_trip", "Value round trip"), ("tokens_per_char_command", "Tok/char command"),
        ("tokens_per_char_func_v1", "Tok/char function"), ("ceiling_eval_json_v2", "Ceiling JSON"),
        ("ceiling_eval_func_v1", "Ceiling function"),
    ]
    _write_table(out_dir, "tokenizer", rows, list(rows[0]), rows, tex_columns)


def _remeasure_table(remeasure_csv: Path, out_dir: Path) -> None:
    """Write the re-measurement of the old models at 128 positions: old metrics beside v2 metrics."""
    keep = {
        "v1_function_accuracy": "v1 tool acc.", "v1_tool_call_exact_match": "v1 exact",
        "v2_tool_accuracy": "v2 tool acc.", "v2_exact_call": "v2 exact",
        "v2_exact_call_lenient": "v2 lenient exact", "ceiling_v2_exact": "Ceiling",
    }
    rows, tex_rows = [], []
    for r in _remeasure_eval_rows(remeasure_csv):
        row: dict[str, Any] = {"model": r["model"], "table": r["table"]}
        for key in keep:
            row[key] = _float(r[key])
        rows.append(row)
        tex_rows.append({**row, "model": r["model"].split(" (")[0]})
    _write_table(out_dir, "remeasure", rows, ["model", "table", *keep], tex_rows, [("model", "Model"), *keep.items()])


@dataclass(frozen=True)
class Comparison:
    """One paired test: model A minus model B on per-row exact call (best checkpoint).

    `same_seeds` limits both sides to their shared seeds (a single-seed ablation against seed 1).
    """

    id: str
    a: ModelKey
    b: ModelKey
    lenient: bool = False
    same_seeds: bool = False


def _per_format(id_: str, a: str, b: str, **kwargs: Any) -> list[Comparison]:
    """One comparison per target format."""
    return [Comparison(f"{id_}_{fmt}", (a, fmt), (b, fmt), **kwargs) for fmt in FORMATS]


MAIN_NOTE = (
    "Main comparisons on strict exact call, best checkpoint. Diff = mean(A) - mean(B) with a 95% "
    "two-level bootstrap CI (eval rows and seeds resampled). A difference is clear when its CI "
    "excludes 0. McNemar: seed-matched pairs with p < .05."
)
EXTRA_NOTE = (
    "Further comparisons, same rule (a difference is clear when its CI excludes 0), except that a "
    "comparison with one seed on each side is never clear: its CI covers the eval rows only, not the "
    "run-to-run variation (an identical rerun of new B func s1 differed by 0.02). Tool-list runs "
    "are compared seed 1 vs seed 1 on the eval rows that fit in 512 tokens with the tool list. The "
    "1k-row comparison uses the grid's protocol (same LR and 25 epochs), which was not tuned for small data."
)
MAIN_COMPARISONS = [
    *_per_format("newA_vs_newB", "newA", "newB"),
    Comparison("json_vs_func_newB", ("newB", "json_v2"), ("newB", "func_v1")),
    *_per_format("oldB512_vs_newB", "oldB512", "newB"),
    *_per_format("newB_vs_newC", "newB", "newC"),
    *_per_format("newB_vs_random", "newB", "random"),
]
EXTRA_COMPARISONS = [
    *_per_format("oldB512_vs_newB_lenient", "oldB512", "newB", lenient=True),
    *_per_format("oldA512_vs_newA", "oldA512", "newA"),
    *_per_format("newA_vs_random", "newA", "random"),
    Comparison("json_vs_func_newA", ("newA", "json_v2"), ("newA", "func_v1")),
    Comparison("json_vs_func_newC", ("newC", "json_v2"), ("newC", "func_v1")),
    Comparison("json_vs_func_random", ("random", "json_v2"), ("random", "func_v1")),
    *_per_format("toollist_vs_newB", "newB-tools", "newB", same_seeds=True),
    Comparison("lowdata_newB_vs_random", ("lowdata-newB", "func_v1"), ("lowdata-random", "func_v1")),
    Comparison("newB_vs_functiongemma", ("newB", "func_v1"), FUNCTIONGEMMA),
]
TEST_COLUMNS = [
    "id", "a", "b", "metric", "seeds_a", "seeds_b", "n_rows", "mean_a", "mean_b", "diff", "ci_low", "ci_high",
    "p_value", *[f"mcnemar_p_s{seed}" for seed in SEEDS], "mcnemar_seeds_p05", "clear",
]
TEST_TEX_COLUMNS = [
    ("comparison", "Comparison"),
    ("diff_ci", "Diff. [95% CI]"),
    ("p_value", "p"),
    ("mcnemar_seeds_p05", "McNemar p<.05"),
]


def _run_comparison(models: Mapping[ModelKey, Model], comparison: Comparison, n_resamples: int) -> dict[str, Any]:
    """Run the two-level bootstrap and a McNemar test per seed pair for one comparison.

    Both sides use only the rows they share: the tool-list runs drop the rows that do not fit
    in 512 tokens. McNemar pairs the same seed on both sides; a single-seed side pairs with
    each seed of the other side.
    """
    a, b = models[comparison.a], models[comparison.b]
    seeds_a, seeds_b = a.seeds, b.seeds
    if comparison.same_seeds:
        seeds_a = seeds_b = sorted(set(a.seeds) & set(b.seeds))
    shared = sorted(set(a.ids) & set(b.ids))
    scores_a = a.scores(seeds_a, shared, comparison.lenient)
    scores_b = b.scores(seeds_b, shared, comparison.lenient)
    boot = two_level_bootstrap(scores_a, scores_b, n_resamples=n_resamples, seed=0)
    row: dict[str, Any] = {
        "id": comparison.id,
        "a": f"{a.label} ({a.format_label})",
        "b": f"{b.label} ({b.format_label})",
        "metric": "exact_call_lenient" if comparison.lenient else "exact_call",
        "seeds_a": len(seeds_a),
        "seeds_b": len(seeds_b),
        "n_rows": scores_a.shape[1],
        "mean_a": float(scores_a.mean()),
        "mean_b": float(scores_b.mean()),
        "diff": boot.diff,
        "ci_low": boot.ci_low,
        "ci_high": boot.ci_high,
        "p_value": boot.p_value,
    }
    common = sorted(set(seeds_a) & set(seeds_b))
    if common:
        pairs = {s: (s, s) for s in common}
    elif len(seeds_b) == 1:
        pairs = {s: (s, seeds_b[0]) for s in seeds_a}
    else:
        pairs = {s: (seeds_a[0], s) for s in seeds_b}
    significant = 0
    for key, (seed_a, seed_b) in pairs.items():
        result = mcnemar(scores_a[seeds_a.index(seed_a)].astype(int), scores_b[seeds_b.index(seed_b)].astype(int))
        row[f"mcnemar_p_s{key}"] = result.p_value
        significant += result.p_value < 0.05
    row["mcnemar_seeds_p05"] = f"{significant}/{len(pairs)}"
    row["clear"] = is_clear(row)
    return row


def is_clear(row: Mapping[str, Any]) -> bool:
    """A difference is clear when its 95% CI excludes 0 and at least one side has several seeds.

    With one seed on each side, the bootstrap resamples only the eval rows, so the CI leaves out
    the run-to-run variation. Two identical runs of new B (function, seed 1) differ by 0.02.
    """
    excludes_zero = row["ci_low"] > 0 or row["ci_high"] < 0
    return excludes_zero and not (int(row["seeds_a"]) == 1 and int(row["seeds_b"]) == 1)


def _tests_tables(models: Mapping[ModelKey, Model], out_dir: Path, n_resamples: int) -> None:
    """Write the main and the further comparison tables; skip a comparison with a missing model.

    The main comparisons have no Holm correction: all 9 give the same verdict with or without it.
    """
    tables = (("tests_main", MAIN_COMPARISONS, MAIN_NOTE), ("tests_extra", EXTRA_COMPARISONS, EXTRA_NOTE))
    for name, comparisons, note in tables:
        available = []
        for c in comparisons:
            if c.a in models and c.b in models:
                available.append(c)
            else:
                print(f"skipped {c.id}: model missing")
        rows, tex_rows = [], []
        for c in available:
            row = _run_comparison(models, c, n_resamples)
            rows.append(row)
            lenient = " [lenient]" if c.lenient else ""
            diff_ci = Tex(f"{row['diff']:+.3f} [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]")
            tex_rows.append({**row, "comparison": f"{row['a']} vs {row['b']}{lenient}", "diff_ci": diff_ci})
        _write_table(out_dir, name, rows, TEST_COLUMNS, tex_rows, TEST_TEX_COLUMNS, note=note)


def _bucket(row: EvalRow) -> str:
    """Return the outcome bucket of a row.

    Tool names are compared with repeats, so a missing, extra or invented call is wrong_tool.
    """
    if exact_by_row([row])[0]:
        return "exact"
    names = sorted(str(call.name) for call in row.pred if call.parsed)
    if not names:
        return "unparsed"
    if names != sorted(str(call.name) for call in row.gold):
        return "wrong_tool"
    return "wrong_args"


def _command(prompt: str) -> str:
    """The command line of a v2 prompt."""
    for line in prompt.splitlines():
        if line.startswith("Command:"):
            return line.removeprefix("Command:").strip()
    return prompt.strip()


def _block(text: str) -> str:
    """A fenced code block (empty output shown as such)."""
    return "```\n" + (text.strip() or "(empty output)") + "\n```"


def _qualitative_markdown(models: Mapping[ModelKey, Model], out_dir: Path) -> None:
    """Write `qualitative.md`: a seeded draw of examples per outcome bucket of the headline run."""
    k, seed = EXAMPLES_PER_BUCKET, EXAMPLE_SEED
    parsed = _parse_run_name(HEADLINE_RUN)
    assert parsed is not None, HEADLINE_RUN
    family, fmt, run_seed = parsed
    headline = models[(family, fmt)].ckpts[run_seed]["best"]
    others: list[tuple[str, Checkpoint]] = []
    if ("random", "func_v1") in models and 1 in models[("random", "func_v1")].ckpts:
        others.append(("random-init (function, seed 1)", models[("random", "func_v1")].ckpts[1]["best"]))
    if FUNCTIONGEMMA in models:
        others.append(("FunctionGemma 270M (zero-shot)", models[FUNCTIONGEMMA].ckpts[0]["best"]))

    buckets: dict[str, list[str]] = {name: [] for name in BUCKETS}
    for record, row in zip(headline.records, headline.rows):
        buckets[_bucket(row)].append(record["id"])
    position = {row_id: i for i, row_id in enumerate(headline.ids)}

    lines = [
        "# Qualitative examples (generated by make_results, ticket 16)",
        "",
        f"Rule (G16-6): headline run `{HEADLINE_RUN}`, best checkpoint. Each eval row goes into one bucket",
        "(exact / wrong_args / wrong_tool / unparsed; a missing or extra call counts as wrong_tool); up to "
        f"{k} rows per bucket are drawn with seed {seed}. "
        "Each is shown beside the other models' output on the same row.",
        "",
    ]
    for bucket in BUCKETS:
        ids = sorted(buckets[bucket])
        drawn = sorted(random.Random(f"{seed}:{bucket}").sample(ids, min(k, len(ids))))
        lines += [f"## {bucket} ({len(ids)} of {len(headline.ids)} rows)", ""]
        for row_id in drawn:
            record = headline.records[position[row_id]]
            lines += [f"### `{row_id}`", "", f"**Command:** {_command(record['prompt'])}", ""]
            lines += ["**Gold:**", _block(json.dumps(record["gold"], ensure_ascii=False)), ""]
            lines += [f"**{HEADLINE_RUN}:**", _block(record["raw_output"]), ""]
            for label, checkpoint in others:
                lines += [f"**{label}:**", _block(checkpoint.records[position[row_id]]["raw_output"]), ""]

    new_runs = [c["best"] for m in _ordered(models, NEW_FAMILIES) for c in m.ckpts.values()]
    if new_runs:
        solved = np.stack([c.exact() for c in new_runs]).max(axis=0)
        never = [row_id for row_id, s in zip(headline.ids, solved) if not s]
        lines += [
            "## Rows every new-model run gets wrong",
            "",
            f"{len(never)} of {len(headline.ids)} eval rows are wrong in all {len(new_runs)} new A/B/C runs "
            "(best checkpoints). First 3 by id:",
            "",
        ]
        for row_id in never[:3]:
            record = headline.records[position[row_id]]
            gold = _block(json.dumps(record["gold"], ensure_ascii=False)).replace("\n", "\n  ")
            lines += [f"- `{row_id}`: {_command(record['prompt'])}", "  " + gold]
    (out_dir / "qualitative.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_results(
    eval_root: Path,
    runs_root: Path,
    out_dir: Path,
    *,
    functiongemma_dir: Path | None = None,
    remeasure_csv: Path | None = None,
    tokenizer_report: Path | None = None,
    lr_sweep_dir: Path | None = None,
    n_resamples: int = 10_000,
) -> None:
    """Regenerate every v2 table, figure and the qualitative examples from the raw eval outputs."""
    models = _load_models(Path(eval_root), Path(runs_root), functiongemma_dir and Path(functiongemma_dir))
    out_dir = Path(out_dir)
    _main_table(models, out_dir)
    _per_tool_table(models, out_dir)
    _subsets_table(models, out_dir)
    _ladder_table(models, out_dir, remeasure_csv, tokenizer_report)
    if tokenizer_report is not None:
        _tokenizer_table(tokenizer_report, out_dir)
    if remeasure_csv is not None:
        _remeasure_table(remeasure_csv, out_dir)
    _tests_tables(models, out_dir, n_resamples)
    results_figures.write_figures(_ordered(models), out_dir / "figures")
    report_figures.write_report_figures(out_dir, Path(eval_root), Path(runs_root), lr_sweep_dir)
    _qualitative_markdown(models, out_dir)


def main(argv: list[str] | None = None) -> None:
    """CLI: `python -m babyactionlm.make_results` with the repo's default paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results/v2"))
    parser.add_argument(
        "--functiongemma-dir", type=Path, default=Path("outputs/eval/functiongemma-270m/zero_shot/eval")
    )
    parser.add_argument("--remeasure", type=Path, default=Path("results/remeasure-128/summary.csv"))
    parser.add_argument("--tokenizer-report", type=Path, default=Path("results/tokenizer/report.json"))
    parser.add_argument("--lr-sweep", type=Path, default=Path("results/lr_sweep"))
    parser.add_argument("--n-resamples", type=int, default=10_000)
    args = parser.parse_args(argv)
    build_results(
        args.eval_root,
        args.runs_root,
        args.out,
        functiongemma_dir=args.functiongemma_dir,
        remeasure_csv=args.remeasure,
        tokenizer_report=args.tokenizer_report,
        lr_sweep_dir=args.lr_sweep,
        n_resamples=args.n_resamples,
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
