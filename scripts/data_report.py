"""Write the v2 data report to outputs/data_report/report.md and report.json.

Ticket 04. The report gives the row counts per split (train, validation, eval, and the grid train rows
after the exclusions), calls per row, gold calls per tool, tool-set strata and rows with only relative dates.
It also gives the token-length table and the exclusion lists from the preflight.
The script also writes the dataset table (Section 3 of the report) to results/v2/tables/dataset.csv.
Run the preflight first:

    python -m babyactionlm.preflight --tokenizer old=../Assignments/Main/models/babyB/final/final
    python scripts/data_report.py

(from the repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from babyactionlm.data import (
    MobileActionRecord,
    gold_calls,
    load_mobile_actions,
    split_records,
    split_train_validation,
    subset_tags,
    tool_set,
)
from babyactionlm.files import write_csv

OUT_DIR = Path("outputs/data_report")
PREFLIGHT = OUT_DIR / "exclusions.json"
DATASET_TABLE = Path("results/v2/tables/dataset.csv")


def split_stats(records: Sequence[MobileActionRecord]) -> dict[str, Any]:
    """Return the row count, calls-per-row histogram, relative-only count and tool-set strata of one split."""
    tags = [subset_tags(record) for record in records]
    return {
        "rows": len(records),
        "n_calls": {str(k): v for k, v in sorted(Counter(t["n_calls"] for t in tags).items())},
        "relative_only_date": sum(bool(t["relative_only_date"]) for t in tags),
        "tool_calls": dict(sorted(Counter(call.name for record in records for call in gold_calls(record)).items())),
        "tool_sets": {"+".join(k): v for k, v in Counter(tool_set(r) for r in records).most_common()},
    }


def build_report(records: Sequence[MobileActionRecord], preflight: dict[str, Any]) -> dict[str, Any]:
    """Assemble the report data from all records and the preflight result."""
    train, validation = split_train_validation(records)
    _, eval_records = split_records(records)
    excluded = set(preflight["main_exclusions"])
    train_grid = [record for record in train if record.id not in excluded]
    splits = (("train", train), ("train_grid", train_grid), ("validation", validation), ("eval", eval_records))
    return {
        "splits": {name: split_stats(rows) for name, rows in splits},
        "window": preflight["window"],
        "lengths": [
            {key: s[key] for key in ("setting", "max_length", "p99_length")} | {"excluded": len(s["excluded"])}
            for s in preflight["settings"]
        ],
        "main_exclusions": preflight["main_exclusions"],
        "ablation_extra_exclusions": preflight["ablation_extra_exclusions"],
        "excluded_rows": excluded_reasons(preflight),
    }


def excluded_reasons(preflight: dict[str, Any]) -> dict[str, list[str]]:
    """Map each excluded row id to every setting's reason for excluding it."""
    reasons: dict[str, list[str]] = {}
    for setting in preflight["settings"]:
        for row in setting["excluded"]:
            reasons.setdefault(row["id"], []).append(row["reason"])
    return reasons


def render_markdown(report: dict[str, Any]) -> str:
    """Render the report as Markdown tables."""
    splits = report["splits"]
    names = list(splits)
    n_calls = sorted({k for s in splits.values() for k in s["n_calls"]})
    lines = ["# Data report (v2)", "", "## Splits", ""]
    lines += ["| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    lines.append("| rows | " + " | ".join(str(splits[n]["rows"]) for n in names) + " |")
    for k in n_calls:
        lines.append(f"| {k} call(s) | " + " | ".join(str(splits[n]["n_calls"].get(k, 0)) for n in names) + " |")
    lines.append("| relative-only date | " + " | ".join(str(splits[n]["relative_only_date"]) for n in names) + " |")

    tools = sorted({t for s in splits.values() for t in s["tool_calls"]})
    lines += ["", "## Gold calls per tool", "", "| tool | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for tool in tools:
        lines.append(f"| {tool} | " + " | ".join(str(splits[n]["tool_calls"].get(tool, 0)) for n in names) + " |")

    lines += ["", "## Tool-set strata", "", "| tool set | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for key in splits["train"]["tool_sets"] | splits["validation"]["tool_sets"] | splits["eval"]["tool_sets"]:
        lines.append(f"| {key} | " + " | ".join(str(splits[n]["tool_sets"].get(key, 0)) for n in names) + " |")

    lines += ["", f"## Token lengths (prompt + target + EOS, window {report['window']})", ""]
    lines += ["| setting | max | p99 | over window |", "|---|---:|---:|---:|"]
    for row in report["lengths"]:
        lines.append(f"| {row['setting']} | {row['max_length']} | {row['p99_length']} | {row['excluded']} |")

    lines += ["", "## Exclusions", ""]
    for title, key in (("Excluded from every run", "main_exclusions"), ("Extra for the tool-list ablation", "ablation_extra_exclusions")):
        ids = report[key]
        lines.append(f"**{title}:** {len(ids)}")
        lines += [f"- `{row_id}`: {'; '.join(report['excluded_rows'][row_id])}" for row_id in ids]
        lines.append("")
    return "\n".join(lines)


def dataset_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the dataset table: gold calls per tool and rows per call count, for grid train and eval."""
    train, eval_split = report["splits"]["train_grid"], report["splits"]["eval"]
    rows = [
        {"item": f"calls:{tool}", "train_grid": train["tool_calls"].get(tool, 0), "eval": eval_split["tool_calls"].get(tool, 0)}
        for tool in sorted(set(train["tool_calls"]) | set(eval_split["tool_calls"]))
    ]
    rows.append({"item": "calls:all", "train_grid": sum(train["tool_calls"].values()), "eval": sum(eval_split["tool_calls"].values())})
    for k in sorted(set(train["n_calls"]) | set(eval_split["n_calls"]), key=int):
        rows.append({"item": f"rows_with_calls:{k}", "train_grid": train["n_calls"].get(k, 0), "eval": eval_split["n_calls"].get(k, 0)})
    rows.append({"item": "rows:all", "train_grid": train["rows"], "eval": eval_split["rows"]})
    return rows


def write_dataset_table(report: dict[str, Any], path: Path = DATASET_TABLE) -> None:
    """Write `dataset_rows` as CSV."""
    write_csv(path, dataset_rows(report), ["item", "train_grid", "eval"])


def main() -> None:
    """Build the report and write report.json and report.md."""
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    report = build_report(load_mobile_actions(), preflight)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(render_markdown(report), encoding="utf-8")
    write_dataset_table(report)
    print(f"wrote {OUT_DIR / 'report.md'}, report.json and {DATASET_TABLE}")


if __name__ == "__main__":
    main()
