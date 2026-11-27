"""Load and split the Mobile Actions dataset."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from babyactionlm.schema import ToolCall, from_dataset_function


@dataclass(frozen=True)
class MobileActionRecord:
    """One example from the Mobile Actions dataset."""
    id: str
    split: str
    tools: list[dict]
    messages: list[dict]


def to_records(rows: Iterable[dict]) -> list[MobileActionRecord]:
    """Turn raw dataset rows into MobileActionRecord objects with stable IDs."""
    records: list[MobileActionRecord] = []
    for index, row in enumerate(rows):
        records.append(
            MobileActionRecord(
                id=f"mobile-actions-{index:06d}",
                split=str(row["metadata"]),
                tools=list(row["tools"]),
                messages=list(row["messages"]),
            )
        )
    return records


def load_mobile_actions(split: str = "train") -> list[MobileActionRecord]:
    """Load the Mobile Actions dataset as a list of records."""
    from datasets import load_dataset

    return to_records(load_dataset("google/mobile-actions", split=split))


def split_records(records: Sequence[MobileActionRecord]) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Split records into the dataset's train and eval sets."""
    train = [record for record in records if record.split == "train"]
    eval_records = [record for record in records if record.split == "eval"]
    return train, eval_records


def split_train_dev_records(
    records: Sequence[MobileActionRecord],
    dev_size: float = 0.1,
    seed: int = 42,
) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Split the train records into train and dev sets, balanced by tool."""
    train_records = [record for record in records if record.split == "train"]
    by_tool: dict[str, list[MobileActionRecord]] = defaultdict(list)
    for record in train_records:
        by_tool[gold_tool_name(record)].append(record)

    rng = random.Random(seed)
    dev_ids: set[str] = set()
    for tool in sorted(by_tool):
        bucket = list(by_tool[tool])
        rng.shuffle(bucket)
        dev_count = max(1, round(len(bucket) * dev_size))
        dev_ids.update(record.id for record in bucket[:dev_count])

    dev = [record for record in train_records if record.id in dev_ids]
    train = [record for record in train_records if record.id not in dev_ids]
    return train, dev


def gold_calls(record: MobileActionRecord) -> list[ToolCall]:
    """Return every gold tool call of a record, in dataset order (rows can have 1-3)."""
    return [from_dataset_function(call["function"]) for call in record.messages[2]["tool_calls"]]


def gold_tool_name(record: MobileActionRecord) -> str:
    """Return the name of the correct tool for a record."""
    return record.messages[2]["tool_calls"][0]["function"]["name"]


def select_eval_records(records: Sequence[MobileActionRecord], cap: int = 1000, seed: int = 42) -> list[MobileActionRecord]:
    """Pick at most cap eval records, sampled evenly across tools."""
    eval_records = [record for record in records if record.split == "eval"]
    if len(eval_records) <= cap:
        return list(eval_records)

    by_tool: dict[str, list[MobileActionRecord]] = defaultdict(list)
    for record in eval_records:
        by_tool[gold_tool_name(record)].append(record)

    rng = random.Random(seed)
    selected: list[MobileActionRecord] = []
    tools = sorted(by_tool)
    base_quota = cap // len(tools)
    remainder = cap % len(tools)
    for index, tool in enumerate(tools):
        quota = base_quota + (1 if index < remainder else 0)
        bucket = list(by_tool[tool])
        rng.shuffle(bucket)
        selected.extend(bucket[:quota])

    selected.sort(key=lambda record: record.id)
    return selected[:cap]
