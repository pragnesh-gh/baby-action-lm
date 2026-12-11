"""Score the ticket 03 re-measurement predictions with the v1 and v2 metrics.

The script reads the prediction JSONL files of the configs in experiments/configs/remeasure_128/.
Run them with `python -m babyactionlm.evaluate <config>` first. The script adds these reference rows:
- majority class (always the most common training tool, no arguments);
- uniform random tool (exact expected value);
- FunctionGemma, scored from its zero-shot predictions (eval split only);
- the tokenizer ceiling: an oracle that outputs the training target perfectly, after the
  encode/decode round trip of the old tokenizer.

MAIN_MODELS are the four models of the v1 report. The other v1.5 trials go to the "extra" table.
The script writes results/remeasure-128/summary.csv, per_tool.csv and by_tag.csv.

Usage (from the repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python scripts/rescore_v1_v2.py
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, cast

from babyactionlm.config import load_yaml
from babyactionlm.data import (
    gold_calls,
    load_mobile_actions,
    select_eval_records,
    split_records,
    split_train_validation_v1,
)
from babyactionlm.files import read_jsonl, write_csv
from babyactionlm.formatting import format_target
from babyactionlm.metrics_v1 import score_predictions
from babyactionlm.metrics_v2 import REAL_TOOLS, EvalRow, OutputFormat, score_rows, tokenizer_ceiling_rows
from babyactionlm.schema import ToolCall, clean_arguments, parse_tool_call

CONFIG_DIR = Path("experiments/configs/remeasure_128")
FUNCTIONGEMMA_PREDICTIONS = Path("outputs/predictions/functiongemma-zero-shot.jsonl")
OUT_DIR = Path("results/remeasure-128")
MAIN_MODELS = {"v1-babyA-json", "v1-babyB-json", "v15-babyA-dsl-3", "v15-babyB-dsl-3"}
TARGET_TO_OUTPUT_FORMAT: dict[str, OutputFormat] = {"json_v1": "json", "dsl_v1": "dsl"}


def eval_row_from_prediction(row: Mapping[str, Any], target_format: str) -> EvalRow:
    """Turn one raw-prediction JSONL row from ``evaluate.py`` into an EvalRow.

    The gold side is every call in the ``gold_calls`` field of the row. The old formats hold one
    call per output, so the prediction is one parsed call. An output that does not parse
    stays in the list as a call with a parse error. A row with ``hit_cap`` used all new tokens
    and did not emit EOS, so it counts as ``no_eos``.
    """
    raw = str(row["raw_text"])
    return EvalRow(
        gold=[ToolCall(name=call["name"], arguments=dict(call["arguments"])) for call in row["gold_calls"]],
        pred=[parse_tool_call(raw)],
        raw=raw,
        fmt=TARGET_TO_OUTPUT_FORMAT[target_format],
        no_eos=bool(row.get("hit_cap", False)),
        command_visible=row.get("command_visible"),
    )


def tool_call_from_dict(data: dict[str, Any]) -> ToolCall:
    """Rebuild a ToolCall from its JSONL dict."""
    return ToolCall(name=data.get("name"), arguments=data.get("arguments") or {}, parse_error=data.get("parse_error"))


def functiongemma_calls(response: str) -> list[ToolCall]:
    """Return every tool call in a stored Ollama response string from the FunctionGemma baseline.

    The ``prediction`` field holds only the first call. The ``response`` field is the repr of
    the full Ollama reply. Its ``message=Message(...)`` part is a valid Python expression, so the
    function parses it with ``ast``. Regexes break on brackets and quotes in argument values.
    ``ast.walk`` is breadth-first, so calls at the same depth keep their written order.
    A reply with no tool calls (a refusal) gives an empty list.
    """
    start = response.find("message=Message(")
    if start < 0:
        return []
    try:
        tree = ast.parse(response[start + len("message=") :], mode="eval")
    except SyntaxError:
        return []
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Function":
            fields = {kw.arg: kw.value for kw in node.keywords}
            try:
                name = ast.literal_eval(fields["name"])
                arguments = clean_arguments(ast.literal_eval(fields["arguments"]) if "arguments" in fields else {})
            except (KeyError, ValueError, TypeError) as exc:
                calls.append(ToolCall(name=None, arguments={}, raw=response, parse_error=str(exc)))
                continue
            calls.append(ToolCall(name=name, arguments=arguments))
    return calls


def majority_tool(golds: Sequence[Sequence[ToolCall]]) -> str:
    """Return the tool name that appears most often across all gold calls."""
    counts = Counter(str(call.name) for calls in golds for call in calls)
    return counts.most_common(1)[0][0]


def majority_rows(golds: Sequence[Sequence[ToolCall]], tool: str) -> list[EvalRow]:
    """Build EvalRows for a model that always predicts ``tool`` with no arguments.

    The scores of these rows give the majority-class floor for each metric.
    """
    call = ToolCall(name=tool, arguments={})
    raw = json.dumps({"name": tool, "arguments": {}})
    return [EvalRow(gold=list(calls), pred=[call], raw=raw, fmt="json") for calls in golds]


def random_expectation(golds: Sequence[Sequence[ToolCall]], n_tools: int = len(REAL_TOOLS)) -> dict[str, float]:
    """Return the expected tool accuracy of a uniformly random tool guess, computed exactly.

    v1 counts only the first gold call, so each row gives 1/n. v2 counts a row as correct
    when the guess is one of its gold tools, so a row with k gold tools gives k/n.
    The argument and exact-call scores are 0, because the guess has no arguments.
    """
    if not golds:
        return {"tool_accuracy_v1": 0.0, "tool_accuracy_v2": 0.0}
    return {
        "tool_accuracy_v1": 1 / n_tools,
        "tool_accuracy_v2": sum(len({c.name for c in calls}) / n_tools for calls in golds) / len(golds),
    }


def tokenizer_ceiling(
    golds: Sequence[Sequence[ToolCall]],
    targets: Sequence[str],
    target_format: str,
    round_trip: Callable[[str], str],
) -> dict[str, float]:
    """Return the best exact-call scores a model can reach through a lossy tokenizer.

    An oracle model outputs the training target of each row perfectly. Its text then goes
    through ``round_trip`` (encode, then decode). The old tokenizer lowercases and drops
    characters such as "+" and "@". The function scores the oracle like a real model.
    The old targets hold only the first gold call, so a multi-call row is never exact in v2.
    """
    rows = tokenizer_ceiling_rows(
        golds, targets, round_trip, lambda text: [parse_tool_call(text)], TARGET_TO_OUTPUT_FORMAT[target_format]
    )
    v1 = score_predictions(
        [calls[0] for calls in golds], [row.pred[0] for row in rows], model="oracle", eval_set="ceiling"
    )
    v2 = score_rows(rows)["summary"]
    return {
        "v1_exact": cast(float, v1["tool_call_exact_match"]),
        "v2_exact": float(v2["exact_call"]),
        "v2_exact_lenient": float(v2["exact_call_lenient"]),
    }


def round_trip_for(model_dir: str) -> Callable[[str], str]:
    """Return the encode/decode round trip of the model tokenizer, decoded as in evaluate.py."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    def round_trip(text: str) -> str:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return str(tokenizer.decode(ids, skip_special_tokens=True)).strip()

    return round_trip


def v1_summary(first_golds: Sequence[ToolCall], preds: Sequence[ToolCall]) -> dict[str, Any]:
    """Score first-call predictions with the frozen v1 metrics; keep only the metric columns."""
    summary = score_predictions(first_golds, preds, model="", eval_set="")
    keys = ("parse_rate", "function_accuracy", "argument_exact_match", "tool_call_exact_match")
    return {f"v1_{key}": summary[key] for key in keys}


def result_row(model: str, eval_set: str, table: str, v1: dict[str, Any], v2: dict[str, Any] | None) -> dict[str, Any]:
    """Combine one model's v1 and v2 summaries into one CSV row."""
    row: dict[str, Any] = {"model": model, "eval_set": eval_set, "table": table, **v1}
    if v2 is not None:
        row.update({f"v2_{key}": value for key, value in v2["summary"].items()})
    return row


def write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write dict rows to CSV, with the union of their keys as columns (first-seen order)."""
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    write_csv(path, rows, columns)


def main() -> None:
    """Score each re-measurement prediction file and the reference rows.

    The FunctionGemma file stores only the first gold call, so the function loads all gold calls by row id.
    """
    all_records = load_mobile_actions()
    train_records, _ = split_records(all_records)
    by_id = {record.id: record for record in all_records}
    splits = {
        "eval": select_eval_records(all_records, cap=1000, seed=42),
        "validation": split_train_validation_v1(all_records, validation_size=0.1, seed=42)[1],
    }
    majority = majority_tool([gold_calls(record) for record in train_records])

    summaries: list[dict[str, Any]] = []
    per_tool: list[dict[str, Any]] = []
    by_tag: list[dict[str, Any]] = []

    def record_result(
        model: str,
        eval_set: str,
        table: str,
        v1: dict[str, Any],
        v2: dict[str, Any] | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Append one model's summary row, and its v2 per-tool and per-tag rows."""
        summaries.append({**result_row(model, eval_set, table, v1, v2), **(extra or {})})
        if v2 is None:
            return
        for tool, metrics in v2["per_tool"].items():
            per_tool.append({"model": model, "eval_set": eval_set, "tool": tool, **metrics})
        for tag, metrics in v2["by_tag"].items():
            by_tag.append({"model": model, "eval_set": eval_set, "tag": tag, **metrics})

    for config_path in sorted(CONFIG_DIR.glob("*.yaml")):
        config = load_yaml(config_path)
        model, eval_set, target_format = config["model_name"], config["eval_set"], config["target_format"]
        rows = read_jsonl(config["raw_predictions_path"])
        expected_ids = [record.id for record in splits[eval_set]]
        if [row["id"] for row in rows] != expected_ids:
            raise ValueError(f"{config_path}: prediction ids do not match the {eval_set} split")
        v1 = v1_summary([tool_call_from_dict(row["gold"]) for row in rows], [tool_call_from_dict(row["prediction"]) for row in rows])
        v2 = score_rows([eval_row_from_prediction(row, target_format) for row in rows])
        golds = [gold_calls(record) for record in splits[eval_set]]
        targets = [format_target(record, target_format) for record in splits[eval_set]]
        ceiling = tokenizer_ceiling(golds, targets, target_format, round_trip_for(config["model_dir"]))
        table = "main" if model in MAIN_MODELS else "extra"
        record_result(model, eval_set, table, v1, v2, {f"ceiling_{key}": value for key, value in ceiling.items()})

    for eval_set, records in splits.items():
        golds = [gold_calls(record) for record in records]
        majority_call = ToolCall(name=majority, arguments={})
        record_result(f"majority-{majority}", eval_set, "reference",
            v1_summary([calls[0] for calls in golds], [majority_call] * len(golds)),
            score_rows(majority_rows(golds, majority)))
        expected = random_expectation(golds)
        summaries.append({
            "model": "uniform-random-tool", "eval_set": eval_set, "table": "reference",
            "v1_function_accuracy": expected["tool_accuracy_v1"],
            "v2_tool_accuracy": expected["tool_accuracy_v2"],
            "v1_tool_call_exact_match": 0.0, "v2_exact_call": 0.0,
        })

    fg_rows = read_jsonl(FUNCTIONGEMMA_PREDICTIONS)
    fg_eval_rows = []
    for row in fg_rows:
        calls = functiongemma_calls(row["response"])
        raw = json.dumps([{"name": c.name, "arguments": c.arguments} for c in calls], ensure_ascii=False)
        fg_eval_rows.append(EvalRow(gold=gold_calls(by_id[row["id"]]), pred=calls, raw=raw if calls else "", fmt="json"))
    record_result("functiongemma-zero-shot (reference; official rerun in ticket 15)", "eval", "reference",
        v1_summary([tool_call_from_dict(row["gold"]) for row in fg_rows], [tool_call_from_dict(row["prediction"]) for row in fg_rows]),
        score_rows(fg_eval_rows))

    write_rows(OUT_DIR / "summary.csv", summaries)
    write_rows(OUT_DIR / "per_tool.csv", per_tool)
    write_rows(OUT_DIR / "by_tag.csv", by_tag)
    print(f"wrote {len(summaries)} summary rows to {OUT_DIR}")


if __name__ == "__main__":
    main()
