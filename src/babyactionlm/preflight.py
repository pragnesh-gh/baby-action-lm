"""Over-length preflight: find the rows that do not fit the 512-token window.

Ticket 04. For each (tokenizer, target format, tool list on/off) setting, it
measures prompt + target + EOS for each row and lists the rows that do not fit. All models
skip the union of the main settings' lists (no tool list). The tool-list ablation also skips
its own extra over-length rows; these rows stay in the main results.

Usage (repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python -m babyactionlm.preflight --tokenizer old=../Assignments/Main/models/babyB/final/final
Add ``--tokenizer new=<path>`` to measure the new tokenizer too.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from babyactionlm.data import MobileActionRecord, load_mobile_actions
from babyactionlm.formatting import format_target, render_prompt
from babyactionlm.target_formats import TARGET_FORMATS
from babyactionlm.train import token_length

MAX_LENGTH = 512
DEFAULT_OUTPUT = Path("outputs/data_report/exclusions.json")


@dataclass(frozen=True)
class Setting:
    """One tokenizer x target format x tool-list combination."""

    tokenizer: str
    target_format: str
    include_tool_list: bool

    @property
    def key(self) -> str:
        """A readable id such as ``old/json_v2/no_tools``."""
        return f"{self.tokenizer}/{self.target_format}/{'tools' if self.include_tool_list else 'no_tools'}"


def example_length(record: MobileActionRecord, setting: Setting, tokenizer: Any) -> int:
    """Return the row's token length (prompt + target + EOS) under a setting."""
    prompt = render_prompt(record, include_tool_list=setting.include_tool_list)
    return token_length(prompt, format_target(record, target_format=setting.target_format), tokenizer)


def _percentile(values: Sequence[int], q: float) -> int:
    """Nearest-rank percentile of integer lengths."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def run_preflight(
    records: Sequence[MobileActionRecord],
    tokenizers: Mapping[str, Any],
    target_formats: Sequence[str] = tuple(TARGET_FORMATS),
    max_length: int = MAX_LENGTH,
) -> dict[str, Any]:
    """Measure every row under every setting and build the exclusion lists.

    ``main_exclusions`` holds the rows that all runs drop. ``ablation_extra_exclusions`` holds
    the rows that only the tool-list ablation drops.
    """
    settings_out: list[dict[str, Any]] = []
    main_ids: set[str] = set()
    tool_list_ids: set[str] = set()
    for name, tokenizer in tokenizers.items():
        for target_format in target_formats:
            for include_tool_list in (False, True):
                setting = Setting(name, target_format, include_tool_list)
                lengths = {record.id: example_length(record, setting, tokenizer) for record in records}
                excluded: list[dict[str, Any]] = [
                    {"id": row_id, "length": length, "reason": f"{length} > {max_length} tokens under {setting.key}"}
                    for row_id, length in lengths.items()
                    if length > max_length
                ]
                (tool_list_ids if include_tool_list else main_ids).update(row["id"] for row in excluded)
                settings_out.append(
                    {
                        "setting": setting.key,
                        "tokenizer": name,
                        "target_format": target_format,
                        "include_tool_list": include_tool_list,
                        "n_rows": len(lengths),
                        "max_length": max(lengths.values()) if lengths else 0,
                        "p99_length": _percentile(list(lengths.values()), 0.99) if lengths else 0,
                        "excluded": excluded,
                    }
                )
    return {
        "window": max_length,
        "settings": settings_out,
        "main_exclusions": sorted(main_ids),
        "ablation_extra_exclusions": sorted(tool_list_ids - main_ids),
    }


def load_exclusions(path: str | Path, include_tool_list: bool = False) -> set[str]:
    """Return the row ids a run must skip: the main list, plus the ablation extras if it uses the tool list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = set(data["main_exclusions"])
    if include_tool_list:
        ids |= set(data["ablation_extra_exclusions"])
    return ids


def main() -> None:
    """Run the preflight over the whole dataset and write the exclusion lists."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description="List rows that do not fit the 512-token window.")
    parser.add_argument("--tokenizer", action="append", required=True, help="name=path, repeatable")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    tokenizers = {}
    for spec in args.tokenizer:
        name, path = spec.split("=", 1)
        tokenizers[name] = AutoTokenizer.from_pretrained(path)
    result = run_preflight(load_mobile_actions(), tokenizers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for setting in result["settings"]:
        print(f"{setting['setting']}: max {setting['max_length']}, p99 {setting['p99_length']}, excluded {len(setting['excluded'])}")
    print(f"main exclusions: {len(result['main_exclusions'])}; ablation extras: {len(result['ablation_extra_exclusions'])}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
