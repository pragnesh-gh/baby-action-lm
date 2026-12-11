"""Load and split the Mobile Actions dataset."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Mapping, NamedTuple, Sequence

from babyactionlm.schema import ToolCall, from_dataset_function

if TYPE_CHECKING:
    from babyactionlm.run_dir import RunConfig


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


DATASET_NAME = "google/mobile-actions"
DATASET_REVISION = "e920309bc2acbc2e99a5e3201cf37df2b9fd9151"


def load_mobile_actions(split: str = "train", revision: str = DATASET_REVISION) -> list[MobileActionRecord]:
    """Load the Mobile Actions dataset, at the pinned Hub revision, as a list of records.

    The pinned revision makes every run read the same rows. ``environment.json`` records it.
    """
    from datasets import load_dataset

    return to_records(load_dataset(DATASET_NAME, split=split, revision=revision))


def split_records(records: Sequence[MobileActionRecord]) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Split records into the dataset's train and eval sets."""
    train = [record for record in records if record.split == "train"]
    eval_records = [record for record in records if record.split == "eval"]
    return train, eval_records


def split_train_validation_v1(
    records: Sequence[MobileActionRecord],
    validation_size: float = 0.1,
    seed: int = 42,
) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Return the v1.5 validation split ("dev"), stratified by the FIRST gold tool only.

    This split must stay bit-identical, so the v1.5 models can be measured again on the rows
    that selected them. New runs use ``split_train_validation``.
    """
    return _stratified_split(records, gold_tool_name, validation_size, seed)


def _stratified_split(
    records: Sequence[MobileActionRecord],
    stratum_of: Callable[[MobileActionRecord], Any],
    validation_size: float,
    seed: int,
    min_stratum_size: int = 1,
) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Split the official train rows into (train, validation), stratified by ``stratum_of``.

    One RNG, seeded with ``seed``, shuffles the strata in sorted order. Each stratum gives
    ``max(1, round(n * validation_size))`` rows to validation. Strata with fewer than
    ``min_stratum_size`` rows stay entirely in train. Both lists keep the dataset order.
    The RNG does not shuffle a stratum that stays in train, so that stratum does not change
    the draws of the strata after it.
    """
    train_records = [record for record in records if record.split == "train"]
    strata: dict[Any, list[MobileActionRecord]] = defaultdict(list)
    for record in train_records:
        strata[stratum_of(record)].append(record)

    rng = random.Random(seed)
    validation_ids: set[str] = set()
    for key in sorted(strata):
        bucket = list(strata[key])
        if len(bucket) < min_stratum_size:
            continue
        rng.shuffle(bucket)
        count = max(1, round(len(bucket) * validation_size))
        validation_ids.update(record.id for record in bucket[:count])

    validation = [record for record in train_records if record.id in validation_ids]
    train = [record for record in train_records if record.id not in validation_ids]
    return train, validation


_TIMESTAMP_RE = re.compile(r"format: (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
_WEEKDAY_RE = re.compile(r"Day of week is (\w+)")
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def parse_date_line(developer_content: str) -> str:
    """Build the prompt's date line from a row's developer message.

    Every row's developer message gives the current time as ``YYYY-MM-DDTHH:MM:SS`` and
    the weekday as ``Day of week is X``. The line keeps minutes, not seconds:
    ``Date: 2025-06-04 (Wednesday) 15:29``. A message without both parts raises.
    """
    timestamp = _TIMESTAMP_RE.search(developer_content)
    weekday = _WEEKDAY_RE.search(developer_content)
    if timestamp is None or weekday is None:
        raise ValueError(f"no date/weekday in developer message: {developer_content!r}")
    moment = datetime.strptime(timestamp.group(1), "%Y-%m-%dT%H:%M:%S")
    day = weekday.group(1)
    if day not in _WEEKDAYS:
        raise ValueError(f"unknown weekday {day!r} in developer message")
    return f"Date: {moment:%Y-%m-%d} ({day}) {moment:%H:%M}"


def tool_set(record: MobileActionRecord) -> tuple[str, ...]:
    """Return the sorted set of gold tool names, e.g. ``("create_calendar_event", "send_email")``."""
    return tuple(sorted({str(call["function"]["name"]) for call in record.messages[2]["tool_calls"]}))


_MONTHS = "January|February|March|April|June|July|August|September|October|November|December"
_ABBREVIATED = r"(?:May|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?"
_ABSOLUTE_DATE_PATTERNS = (
    re.compile(rf"\b(?:{_MONTHS})\b"),
    re.compile(rf"\b{_ABBREVIATED}\s+\d{{1,2}}\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_ABBREVIATED}(?!\w)"),
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}(?!\d)"),
    re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"),
    re.compile(r"\b\d{1,2}(?:st|nd|rd|th)\b", re.IGNORECASE),
)


def has_absolute_date(text: str) -> bool:
    """Return True if text names a calendar date: a month, a numeric date or an ordinal day.

    A full month name counts only with a capital letter. "May" and short names ("Jan", "Sept.")
    count only next to a day number, so the verb "may" and the name "Jan" are not dates.
    An ISO date counts also when a time follows it ("2026-12-14T15:00:00").
    """
    return any(pattern.search(text) for pattern in _ABSOLUTE_DATE_PATTERNS)


def subset_tags(record: MobileActionRecord) -> dict[str, int | bool]:
    """Return a row's reporting-subset tags. The tags never change the scores.

    ``n_calls`` is the number of gold calls. ``relative_only_date`` is True when a gold call
    has a ``datetime`` argument but the command names no absolute date, so the model must
    work the date out from the prompt's date line ("tomorrow", "next Monday").
    """
    calls = record.messages[2]["tool_calls"]
    has_datetime = any((call["function"].get("arguments") or {}).get("datetime") is not None for call in calls)
    command = str(record.messages[1]["content"])
    return {
        "n_calls": len(calls),
        "relative_only_date": has_datetime and not has_absolute_date(command),
    }


SPLIT_SEED = 42
MIN_STRATUM_SIZE = 3


def split_train_validation(
    records: Sequence[MobileActionRecord],
    validation_size: float = 0.1,
    split_seed: int = SPLIT_SEED,
) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Split the official train rows into train and validation (the v2 split).

    The strata are the ``tool_set`` values, so one key covers the tools and the number of calls.
    Each stratum gives ``max(1, round(n * validation_size))`` rows to validation. Strata with
    fewer than 3 rows stay entirely in train. The split has its own RNG, seeded with
    ``split_seed`` only, so it never depends on the training seed. Both lists keep the dataset order.
    """
    return _stratified_split(records, tool_set, validation_size, split_seed, MIN_STRATUM_SIZE)


VALIDATION_SOURCES = ("validation", "validation_v1")


def split_for_source(
    records: Sequence[MobileActionRecord],
    source: str,
    validation_size: float = 0.1,
    split_seed: int = SPLIT_SEED,
) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Return (train, validation) for a config's ``validation_source``/``eval_source``.

    ``validation`` is the v2 split. ``validation_v1`` is the v1.5 ("dev") split.
    """
    if source == "validation":
        return split_train_validation(records, validation_size=validation_size, split_seed=split_seed)
    if source == "validation_v1":
        return split_train_validation_v1(records, validation_size=validation_size, seed=split_seed)
    raise ValueError(f"unknown validation source {source!r}; expected one of {VALIDATION_SOURCES}")


def split_from_config(
    records: Sequence[MobileActionRecord], config: Mapping[str, Any], source_key: str
) -> tuple[list[MobileActionRecord], list[MobileActionRecord]]:
    """Return (train, validation) for the source named by ``config[source_key]``.

    Reads ``validation_size`` (default 0.1) and ``split_seed`` (default 42) from the config.
    """
    return split_for_source(
        records,
        str(config[source_key]),
        validation_size=float(config.get("validation_size", 0.1)),
        split_seed=int(config.get("split_seed", SPLIT_SEED)),
    )


def limit_rows(records: Sequence[MobileActionRecord], limit: int | None, seed: int) -> list[MobileActionRecord]:
    """Return a seeded random sample of ``limit`` rows in dataset order, or every row if no limit applies.

    The splits are sorted by tool, so the first N rows would cover only the first tools.
    """
    if limit is None or limit >= len(records):
        return list(records)
    keep = set(random.Random(seed).sample(range(len(records)), limit))
    return [record for index, record in enumerate(records) if index in keep]


RUN_SPLITS = ("train", "validation", "eval")


class RunRows(NamedTuple):
    """A run's rows for one split, and how many rows the exclusion list removed from it."""

    rows: list[MobileActionRecord]
    n_excluded: int


def run_exclusions(config: RunConfig) -> set[str]:
    """Return the ids of the run's over-length rows from ``exclusions_path``, or no ids without that list."""
    if not config.exclusions_path:
        return set()
    # I import here, not at the top: preflight imports this module.
    from babyactionlm.preflight import load_exclusions

    return load_exclusions(config.exclusions_path, include_tool_list=config.include_tool_list)


def rows_for_run(
    config: RunConfig,
    split: str,
    records: Sequence[MobileActionRecord] | None = None,
    excluded: Collection[str] | None = None,
) -> RunRows:
    """Return the rows a v2 run uses for ``split`` (train, validation or eval), in dataset order.

    The steps always run in this order, because each seeded draw depends on the rows it gets:
    1. split: train and validation come from the run's own split (``validation_source``,
       ``validation_size``, ``split_seed``); eval is the official eval rows;
    2. exclusions: drop the over-length rows of ``exclusions_path``;
    3. limit or subset, one seeded draw (``limit_rows``): a low-data run keeps
       ``train_subset["n"]`` train rows, drawn with ``train_subset["seed"]``; a smoke
       run keeps ``train_limit`` train rows or ``eval_limit`` rows of the other splits, drawn
       with ``split_seed``. RunConfig refuses ``train_subset`` together with ``train_limit``.

    ``records`` defaults to the whole dataset (``load_mobile_actions()``) and ``excluded`` to
    ``run_exclusions(config)``. A caller that needs two splits passes both, so the two splits come
    from one read of the dataset and of the exclusion list.
    """
    if split not in RUN_SPLITS:
        raise ValueError(f"split must be one of {RUN_SPLITS}, not {split!r}")
    if records is None:
        records = load_mobile_actions()
    if split == "eval":
        rows = [record for record in records if record.split == "eval"]
    else:
        train, validation = split_for_source(
            records,
            str(config.validation_source),
            validation_size=float(config.validation_size),
            split_seed=int(config.split_seed),
        )
        rows = train if split == "train" else validation

    if excluded is None:
        excluded = run_exclusions(config)
    n_before = len(rows)
    rows = [record for record in rows if record.id not in excluded]
    n_excluded = n_before - len(rows)

    if split != "train":
        limit, seed = config.eval_limit, config.split_seed
    elif config.train_subset is not None:
        limit, seed = config.train_subset["n"], config.train_subset["seed"]
    else:
        limit, seed = config.train_limit, config.split_seed
    return RunRows(limit_rows(rows, limit, seed=seed), n_excluded)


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
