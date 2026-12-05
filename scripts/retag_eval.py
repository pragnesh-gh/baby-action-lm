"""Recompute the reporting-subset tags of saved evaluations, without generating again.

Subset tags (``n_calls``, ``relative_only_date``) never change scoring; they only group rows for
the subset table. When the tag rule in ``babyactionlm.data.subset_tags`` changes, this script
re-tags every ``predictions.jsonl`` under the eval root and rewrites ``by_tag`` in its
``metrics.json``. It first scores the saved predictions again and checks that every other
metric (summary, per_tool, confusion) is unchanged, so a run is only updated when the saved
predictions reproduce the saved metrics exactly.

Usage (dry run first, then write):
    python scripts/retag_eval.py
    python scripts/retag_eval.py --write
Then rebuild the tables: ``python -m babyactionlm.make_results``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from babyactionlm import evaluate_v2, functiongemma
from babyactionlm.data import load_mobile_actions, subset_tags

SCORED_KEYS = ("summary", "per_tool", "confusion")


def _same(a: Any, b: Any) -> bool:
    """Compare two metric blocks after a JSON round trip (tuples and lists compare equal)."""
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def retag_dir(directory: Path, tags_by_id: dict[str, dict[str, Any]], write: bool) -> tuple[int, dict[str, Any]]:
    """Re-tag one eval directory; return (rows whose tags changed, new by_tag)."""
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    lines = (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    changed = 0
    for row in rows:
        new = tags_by_id[row["id"]]
        if row["tags"] != new:
            changed += 1
            row["tags"] = new
    fmt = functiongemma.NATIVE_OUTPUT if "functiongemma" in str(directory) else metrics["target_format"]
    scored = evaluate_v2.score_predictions(rows, fmt)
    for key in SCORED_KEYS:
        if key in metrics and not _same(metrics[key], scored[key]):
            raise SystemExit(f"{directory}: saved {key} does not reproduce; not touching this run")
    if write and (changed or not _same(metrics["by_tag"], scored["by_tag"])):
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
        (directory / "predictions.jsonl").write_text(text, encoding="utf-8")
        metrics["by_tag"] = scored["by_tag"]
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return changed, scored["by_tag"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--write", action="store_true", help="rewrite predictions.jsonl and metrics.json")
    args = parser.parse_args()
    tags_by_id = {record.id: subset_tags(record) for record in load_mobile_actions()}
    dirs = sorted(path.parent for path in args.eval_root.rglob("predictions.jsonl") if (path.parent / "metrics.json").is_file())
    total = 0
    for directory in dirs:
        changed, by_tag = retag_dir(directory, tags_by_id, args.write)
        total += changed
        rel = by_tag.get("relative_only_date", {})
        print(f"{directory}: {changed} rows re-tagged; relative_only_date n={rel.get('n')} exact={rel.get('exact_call')}")
    print(f"{len(dirs)} eval directories, {total} re-tagged rows, {'written' if args.write else 'dry run'}")


if __name__ == "__main__":
    main()
