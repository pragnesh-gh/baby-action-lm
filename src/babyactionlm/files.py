"""Small file helpers shared by the scripts: read JSONL, write a CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts. Blank lines are skipped."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
    extrasaction: Literal["raise", "ignore"] = "raise",
) -> None:
    """Write rows to a UTF-8 CSV with a header row, and make the parent folder.

    ``columns`` defaults to the keys of the first row. A key that is not a column raises
    ValueError, unless ``extrasaction="ignore"``. A missing key or a ``None`` value becomes an
    empty cell.
    """
    rows = list(rows)
    if columns is None:
        columns = list(rows[0]) if rows else []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)
