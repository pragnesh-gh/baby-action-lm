"""Eval pipeline v2 (ticket 07): batched greedy generation in a 512-token window, no truncation.

It reads a training run directory and generates for every row of a split until EOS or a full
window. It writes predictions and metrics to ``outputs/eval/<run>/<ckpt>/<split>/``. It never
writes to the curated ``results/`` folder.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from babyactionlm.data import MobileActionRecord, gold_calls, rows_for_run, subset_tags
from babyactionlm.formatting import format_example
from babyactionlm.metrics_v2 import EvalRow, OutputFormat, score_rows
from babyactionlm.preflight import MAX_LENGTH
from babyactionlm.run_dir import SELECTION_FILE, RunConfig, is_complete, load_run_config, read_selection
from babyactionlm.schema import ToolCall
from babyactionlm.target_formats import target_format as get_target_format

DEFAULT_BATCH_SIZE = 64
SPLITS = ("validation", "eval")
DEFAULT_OUT_ROOT = Path("outputs/eval")
CURATED_RESULTS = Path("results")


@dataclass(frozen=True)
class RunSpec:
    """One checkpoint of a training run, plus the run's own ``RunConfig``."""

    name: str
    checkpoint_name: str
    checkpoint_dir: Path
    config: RunConfig


@dataclass(frozen=True)
class Generation:
    """One row's greedy output.

    ``token_ids`` has no EOS. ``n_generated`` counts every new token, the EOS too. ``no_eos``
    is True when the output filled the window without EOS: the model did not learn to stop.
    """

    token_ids: list[int]
    n_generated: int
    no_eos: bool


def load_run(run_dir: str | Path, ckpt: str) -> RunSpec:
    """Read a run directory and turn ``ckpt`` (best, last or epoch_NN) into a checkpoint folder.

    The run's own ``config.yaml`` gives format, tokenizer, RoPE scaling, tool-list flag and split
    settings, so they always match training. A config without ``exclusions_path`` raises ValueError.
    """
    run_dir = Path(run_dir)
    config = load_run_config(run_dir / "config.yaml")
    if not config.exclusions_path:
        raise ValueError(f"{run_dir / 'config.yaml'} has no exclusions_path; eval must skip the preflight rows")

    if ckpt in ("best", "last"):
        if not is_complete(run_dir):
            raise ValueError(f"--ckpt {ckpt} needs {run_dir / SELECTION_FILE}, which does not exist")
        checkpoint_name = str(read_selection(run_dir)[ckpt])
    elif re.fullmatch(r"epoch_\d+", ckpt):
        checkpoint_name = ckpt
    else:
        raise ValueError(f"checkpoint must be best, last or epoch_NN, not {ckpt!r}")

    checkpoint_dir = run_dir / "checkpoints" / checkpoint_name
    if not checkpoint_dir.is_dir():
        raise ValueError(f"checkpoint {checkpoint_name} not found at {checkpoint_dir}")
    return RunSpec(run_dir.name, checkpoint_name, checkpoint_dir, config)


def load_model(spec: RunSpec, window: int = MAX_LENGTH) -> Any:
    """Load the checkpoint with the run's RoPE scaling. A model shorter than the window raises ValueError."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(spec.checkpoint_dir)
    if spec.config.rope_scaling:
        config.rope_scaling = dict(spec.config.rope_scaling)
        config.max_position_embeddings = window
    max_positions = int(getattr(config, "max_position_embeddings", 0))
    if max_positions < window:
        raise ValueError(
            f"{spec.checkpoint_dir} has max_position_embeddings={max_positions} < {window}; "
            "set rope_scaling in the run's config.yaml for old 128-token models"
        )
    return AutoModelForCausalLM.from_pretrained(spec.checkpoint_dir, config=config)


def _generate_chunk(model: Any, prompts: list[list[int]], eos_id: int, pad_id: int, window: int) -> list[Generation]:
    """Generate for one batch until every row has EOS or a full window.

    One ``generate()`` call stops when the LONGEST row fills the window. A shorter row without
    EOS gets another round from its prompt plus its output so far. Thus each row gets exactly the
    tokens it would get alone. The longest pending row always finishes, so the loop ends.
    """
    import torch

    generated: list[list[int]] = [[] for _ in prompts]
    stopped = [False] * len(prompts)
    pending = list(range(len(prompts)))

    while pending:
        sequences = [prompts[i] + generated[i] for i in pending]
        width = max(len(seq) for seq in sequences)
        input_ids = [[pad_id] * (width - len(seq)) + seq for seq in sequences]
        attention_mask = [[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences]
        with torch.no_grad():
            output = model.generate(
                input_ids=torch.tensor(input_ids, device=model.device),
                attention_mask=torch.tensor(attention_mask, device=model.device),
                max_new_tokens=window - width,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
        still_pending = []
        for i, new in zip(pending, output[:, width:].tolist(), strict=True):
            if eos_id in new:
                generated[i] += new[: new.index(eos_id)]
                stopped[i] = True
            else:
                generated[i] += new
                if len(prompts[i]) + len(generated[i]) < window:
                    still_pending.append(i)
        pending = still_pending

    rows = []
    for prompt, tokens, has_eos in zip(prompts, generated, stopped, strict=True):
        n_generated = len(tokens) + int(has_eos)
        if len(prompt) + n_generated > window:
            raise RuntimeError(f"prompt + generation is {len(prompt) + n_generated} tokens > {window}")
        rows.append(Generation(tokens, n_generated=n_generated, no_eos=not has_eos))
    return rows


def generate_batch(
    model: Any,
    prompts: list[list[int]],
    *,
    eos_token_id: int,
    pad_token_id: int,
    window: int = MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[Generation]:
    """Greedy-generate for every prompt in batches, until EOS or a full window; never truncate.

    The results come back in input order. A prompt with no room left in the window raises
    ValueError. The batches start with the longest prompts, so each batch needs little padding
    and an out-of-memory error comes in the first batch. On CUDA out-of-memory, the batch size
    goes down by half and the batch runs again. The smaller size stays for the rest of the run.
    Out of memory at batch size 1 is raised.
    """
    import torch

    too_long = [len(prompt) for prompt in prompts if len(prompt) >= window]
    if too_long:
        raise ValueError(f"{len(too_long)} prompt(s) leave no room in the {window}-token window (longest {max(too_long)})")

    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    results: dict[int, Generation] = {}
    start = 0
    while start < len(order):
        chunk = order[start : start + batch_size]
        try:
            rows = _generate_chunk(model, [prompts[i] for i in chunk], eos_token_id, pad_token_id, window)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"CUDA out of memory: retrying with batch size {batch_size}")
            continue
        for i, row in zip(chunk, rows, strict=True):
            results[i] = row
        start += len(chunk)
    return [results[i] for i in range(len(prompts))]


def _same_text(text: str, calls: list[ToolCall]) -> str:
    """Return the text unchanged (the calls are not needed)."""
    return text


@dataclass(frozen=True)
class OutputReader:
    """How to score one kind of raw model output.

    ``parse`` turns the output into calls. metrics_v2 finds the tool names (those of cut-off
    calls too) with its ``metrics_format`` regex in ``names_text(output, calls)``, which gets the
    calls ``parse`` gave. For the v2 target formats that text is the output itself.
    FunctionGemma's reader is in ``functiongemma``.
    """

    parse: Callable[[str], list[ToolCall]]
    metrics_format: OutputFormat
    names_text: Callable[[str, list[ToolCall]], str] = _same_text


def _reader(target_format: str | OutputReader) -> OutputReader:
    """A v2 target format name (``json_v2``, ``func_v1``) or a ready reader."""
    if isinstance(target_format, OutputReader):
        return target_format
    target = get_target_format(target_format)
    return OutputReader(target.parse, target.metrics_format)


def prediction_record(
    record: MobileActionRecord,
    prompt: str,
    raw_output: str,
    generation: Generation,
    target_format: str | OutputReader,
) -> dict[str, Any]:
    """Build one ``predictions.jsonl`` row: prompt, raw output, parsed calls, gold, tags, ``no_eos``."""
    parsed = _reader(target_format).parse(raw_output)
    return {
        "id": record.id,
        "prompt": prompt,
        "raw_output": raw_output,
        "parsed_calls": [{"name": c.name, "arguments": c.arguments, "parse_error": c.parse_error} for c in parsed],
        "gold": [{"name": c.name, "arguments": c.arguments} for c in gold_calls(record)],
        "tags": subset_tags(record),
        "no_eos": generation.no_eos,
        "n_generated_tokens": generation.n_generated,
    }


def eval_row(row: dict[str, Any], target_format: str | OutputReader) -> EvalRow:
    """Turn a prediction row back into an ``EvalRow``. It parses the raw output again and does not trust the stored calls."""
    reader = _reader(target_format)
    tags = ("relative_only_date",) if row["tags"].get("relative_only_date") else ()
    pred = reader.parse(row["raw_output"])
    return EvalRow(
        gold=[ToolCall(name=c["name"], arguments=c["arguments"]) for c in row["gold"]],
        pred=pred,
        raw=reader.names_text(row["raw_output"], pred),
        fmt=reader.metrics_format,
        no_eos=bool(row["no_eos"]),
        tags=tags,
    )


def score_predictions(rows: list[dict[str, Any]], target_format: str | OutputReader) -> dict[str, Any]:
    """Score prediction rows with the metrics_v2 metrics. ``by_tag`` gives the single/multi and relative-only subsets."""
    return score_rows([eval_row(row, target_format) for row in rows])


def write_eval_outputs(out_dir: str | Path, records: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    """Write ``predictions.jsonl`` (one record per line) and ``metrics.json`` to ``out_dir``, as UTF-8."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate_run(
    run_dir: str | Path,
    ckpt: str,
    split: str,
    *,
    out_root: str | Path = DEFAULT_OUT_ROOT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    limit: int | None = None,
) -> Path:
    """Evaluate one checkpoint of a run on a split and write predictions and metrics; return the output folder.

    The folder is ``<out_root>/<run>/<ckpt>/<split>``, or ``<split>_limit<N>`` for a ``limit``
    smoke test, so it never overwrites a full evaluation. A folder inside ``results/`` raises ValueError.
    The split keeps all its rows, because ``eval_limit`` only shortens the validation of smoke
    training runs. The over-length rows are skipped and counted in ``n_excluded``.
    """
    import torch
    from transformers import AutoTokenizer

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    spec = load_run(run_dir, ckpt)
    config = spec.config
    out_dir = Path(out_root) / spec.name / ckpt / (split if limit is None else f"{split}_limit{limit}")
    if out_dir.resolve().is_relative_to(CURATED_RESULTS.resolve()):
        raise ValueError(f"refusing to write eval outputs into curated {CURATED_RESULTS}/: {out_dir}")
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(spec).to(device).eval()

    kept, n_excluded = rows_for_run(replace(config, eval_limit=None), split)
    if limit is not None:
        kept = kept[:limit]

    prompts = [format_example(record, config.target_format, config.include_tool_list).prompt for record in kept]
    prompt_ids = [list(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    started = time.perf_counter()
    generations = generate_batch(model, prompt_ids, eos_token_id=eos_id, pad_token_id=pad_id, batch_size=batch_size)
    seconds = time.perf_counter() - started

    rows = []
    for record, prompt, generation in zip(kept, prompts, generations, strict=True):
        raw_output = tokenizer.decode(generation.token_ids, skip_special_tokens=True)
        rows.append(prediction_record(record, prompt, raw_output, generation, config.target_format))
    metrics = {
        "run": spec.name,
        "ckpt": ckpt,
        "checkpoint": spec.checkpoint_name,
        "split": split,
        "target_format": config.target_format,
        "include_tool_list": config.include_tool_list,
        "rope_scaling": config.rope_scaling,
        "n_rows": len(rows),
        "n_excluded": n_excluded,
        "exclusions_path": config.exclusions_path,
        "limit": limit,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "generation_seconds": round(seconds, 2),
        **score_predictions(rows, config.target_format),
    }
    write_eval_outputs(out_dir, rows, metrics)
    return out_dir


def main() -> None:
    """Command line: ``python -m babyactionlm.evaluate_v2 --run runs/<run> --ckpt best --split eval``."""
    parser = argparse.ArgumentParser(description="Evaluate a v2 training run (batched, 512 window, no truncation).")
    parser.add_argument("--run", required=True, type=Path, help="run directory (runs/<run>)")
    parser.add_argument("--ckpt", required=True, help="best, last or epoch_NN")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N rows (smoke tests)")
    args = parser.parse_args()

    out_dir = evaluate_run(
        args.run, args.ckpt, args.split, out_root=args.out_root, batch_size=args.batch_size, limit=args.limit
    )
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    summary = metrics["summary"]
    print(
        f"{metrics['n_rows']} rows ({metrics['n_excluded']} excluded) in {metrics['generation_seconds']} s on "
        f"{metrics['device']}: exact_call {summary['exact_call']:.3f}, no_eos_rate {summary['no_eos_rate']:.3f}"
    )
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
