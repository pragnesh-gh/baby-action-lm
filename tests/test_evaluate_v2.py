import json
import os
from pathlib import Path

import pytest

from babyactionlm.evaluate_v2 import generate_batch, load_run


def make_run(tmp_path: Path, config: str, selection: dict | None = None, epochs=(1, 2, 3)) -> Path:
    run = tmp_path / "runs" / "babyB-json_v2-s1"
    for epoch in epochs:
        (run / "checkpoints" / f"epoch_{epoch:02d}").mkdir(parents=True)
    (run / "config.yaml").write_text(config, encoding="utf-8")
    if selection is not None:
        (run / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
    return run


CONFIG = """run_name: babyB-json_v2-s1
base_model_dir: models/base
tokenizer_dir: models/tok
target_format: json_v2
train_seed: 1
learning_rate: 0.0003
include_tool_list: true
rope_scaling: {type: linear, factor: 4}
exclusions_path: outputs/data_report/exclusions.json
validation_size: 0.2
"""

SELECTION = {"best": "epoch_02", "last": "epoch_03", "best_val_loss": 0.41}
MINIMAL = "run_name: r\nbase_model_dir: base\ntarget_format: func_v1\ntrain_seed: 1\nlearning_rate: 0.001\n"


def test_best_resolves_through_selection_json(tmp_path):
    run = make_run(tmp_path, CONFIG, SELECTION)

    spec = load_run(run, "best")

    assert spec.name == "babyB-json_v2-s1"
    assert spec.checkpoint_name == "epoch_02"
    assert spec.checkpoint_dir == run / "checkpoints" / "epoch_02"
    # Everything else is ticket 06's RunConfig, read from the run's own config.yaml (G07-4).
    assert spec.config.target_format == "json_v2"
    assert spec.config.tokenizer_dir == "models/tok"
    assert spec.config.include_tool_list is True
    assert spec.config.rope_scaling == {"type": "linear", "factor": 4}
    assert spec.config.exclusions_path == "outputs/data_report/exclusions.json"
    assert spec.config.validation_size == 0.2


def test_last_and_explicit_epoch(tmp_path):
    run = make_run(tmp_path, CONFIG, SELECTION)

    assert load_run(run, "last").checkpoint_name == "epoch_03"
    assert load_run(run, "epoch_01").checkpoint_dir == run / "checkpoints" / "epoch_01"


@pytest.mark.parametrize(
    "ckpt, config, selection, message",
    [
        ("epoch_09", CONFIG, SELECTION, "epoch_09"),  # checkpoint not on disk
        ("best", CONFIG, None, "selection.json"),  # best needs selection.json
        ("newest", CONFIG, SELECTION, "best, last or epoch_NN"),
        ("best", MINIMAL.replace("func_v1", "json_v1"), SELECTION, "json_v1"),  # v1 formats are not v2
        ("best", MINIMAL + "tokenizer: tok\n", SELECTION, "unknown config key"),  # ticket 06 schema
        ("best", MINIMAL, SELECTION, "exclusions_path"),  # G07-6: eval must know which rows to skip
    ],
)
def test_bad_runs_fail_loudly(tmp_path, ckpt, config, selection, message):
    run = make_run(tmp_path, config, selection)

    with pytest.raises(ValueError, match=message):
        load_run(run, ckpt)


def test_eval_refuses_to_write_into_curated_results(tmp_path):
    from babyactionlm.evaluate_v2 import evaluate_run

    run = make_run(tmp_path, CONFIG, SELECTION)

    with pytest.raises(ValueError, match="refusing to write"):
        evaluate_run(run, "best", "eval", out_root=Path("results") / "eval", limit=5)


# --- batched generation (G07-1, G07-2) ---------------------------------------------------

WINDOW = 48
PAD = 0


@pytest.fixture(scope="module")
def tiny_model():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=WINDOW,
    )
    return LlamaForCausalLM(config).eval()


@pytest.fixture(scope="module")
def prompts():
    import random

    rng = random.Random(7)
    return [[rng.randrange(1, 40) for _ in range(rng.randrange(3, 40))] for _ in range(50)]


@pytest.fixture(scope="module")
def eos_id(tiny_model, prompts):
    """Pick an EOS id the random model emits for some prompts but not all, so both endings are tested."""
    from collections import Counter

    rows = generate_batch(tiny_model, prompts, eos_token_id=PAD, pad_token_id=PAD, window=WINDOW, batch_size=64)
    seen = Counter(token for row in rows for token in set(row.token_ids))
    return min(seen, key=lambda token: abs(seen[token] - len(prompts) / 2))


def test_batched_generation_equals_batch_of_one(tiny_model, prompts, eos_id):
    batched = generate_batch(tiny_model, prompts, eos_token_id=eos_id, pad_token_id=PAD, window=WINDOW, batch_size=64)
    single = [
        generate_batch(tiny_model, [p], eos_token_id=eos_id, pad_token_id=PAD, window=WINDOW, batch_size=1)[0]
        for p in prompts
    ]

    assert batched == single
    assert any(row.no_eos for row in batched) and not all(row.no_eos for row in batched)


def test_generation_stops_at_eos_or_a_full_window(tiny_model, prompts, eos_id):
    rows = generate_batch(tiny_model, prompts, eos_token_id=eos_id, pad_token_id=PAD, window=WINDOW, batch_size=16)

    for prompt, row in zip(prompts, rows):
        assert eos_id not in row.token_ids
        if row.no_eos:
            assert len(prompt) + row.n_generated == WINDOW  # filled the window, never stopped
            assert row.n_generated == len(row.token_ids)
        else:
            assert row.n_generated == len(row.token_ids) + 1  # the EOS counts as generated
            assert len(prompt) + row.n_generated <= WINDOW


def test_prompt_that_fills_the_window_fails_loudly(tiny_model):
    with pytest.raises(ValueError, match="window"):
        generate_batch(tiny_model, [[1] * WINDOW], eos_token_id=2, pad_token_id=PAD, window=WINDOW)


class SmallGpu:
    """Wraps a model; ``generate`` raises CUDA OOM for batches larger than ``fits``."""

    def __init__(self, model, fits):
        self.model, self.fits, self.batch_sizes = model, fits, []

    @property
    def device(self):
        return self.model.device

    def generate(self, input_ids, **kwargs):
        import torch

        self.batch_sizes.append(input_ids.shape[0])
        if input_ids.shape[0] > self.fits:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return self.model.generate(input_ids=input_ids, **kwargs)


def test_cuda_oom_halves_the_batch_and_retries(tiny_model, prompts, eos_id):
    expected = generate_batch(tiny_model, prompts, eos_token_id=eos_id, pad_token_id=PAD, window=WINDOW, batch_size=64)
    small = SmallGpu(tiny_model, fits=10)

    rows = generate_batch(small, prompts, eos_token_id=eos_id, pad_token_id=PAD, window=WINDOW, batch_size=64)

    assert rows == expected
    assert small.batch_sizes[:4] == [50, 32, 16, 8]  # 50 rows: 64 -> 32 -> 16 -> 8
    assert all(size <= 8 for size in small.batch_sizes[3:])


def test_oom_at_batch_one_is_raised(tiny_model, prompts, eos_id):
    import torch

    with pytest.raises(torch.cuda.OutOfMemoryError):
        generate_batch(SmallGpu(tiny_model, fits=0), prompts[:3], eos_token_id=eos_id, pad_token_id=PAD, window=WINDOW)


# --- prediction rows and scoring (G07-5) ---------------------------------------------------

DEVELOPER = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2025-06-04T15:29:23\n"
    "Day of week is Wednesday\n"
)


def _record(command, calls):
    from babyactionlm.data import to_records

    row = {
        "metadata": "eval",
        "tools": [],
        "messages": [
            {"role": "developer", "content": DEVELOPER},
            {"role": "user", "content": command},
            {"role": "assistant", "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]},
        ],
    }
    return to_records([row])[0]


MEETING = _record(
    "Add lunch with Sam tomorrow at noon",
    [("create_calendar_event", {"title": "Lunch with Sam", "datetime": "2025-06-05T12:00:00"})],
)
TWO_CALLS = _record(
    "Turn on the flashlight and open wifi settings",
    [("turn_on_flashlight", {}), ("open_wifi_settings", {})],
)


def test_prediction_record_holds_prompt_output_parsed_calls_gold_and_tags():
    from babyactionlm.evaluate_v2 import Generation, prediction_record

    raw = 'create_calendar_event(title="Lunch with Sam", datetime="2025-06-05T12:00:00")'
    row = prediction_record(MEETING, "PROMPT", raw, Generation([5, 6], n_generated=3, no_eos=False), "func_v1")

    assert row == {
        "id": MEETING.id,
        "prompt": "PROMPT",
        "raw_output": raw,
        "parsed_calls": [
            {"name": "create_calendar_event", "arguments": {"title": "Lunch with Sam", "datetime": "2025-06-05T12:00:00"},
             "parse_error": None}
        ],
        "gold": [{"name": "create_calendar_event", "arguments": {"title": "Lunch with Sam", "datetime": "2025-06-05T12:00:00"}}],
        "tags": {"n_calls": 1, "relative_only_date": True},
        "no_eos": False,
        "n_generated_tokens": 3,
    }


def test_score_predictions_gives_ticket_02_metrics_with_subsets():
    from babyactionlm.evaluate_v2 import Generation, eval_row, prediction_record, score_predictions

    # The format is passed by its keyword name, target_format, as callers may do.
    rows = [
        prediction_record(
            MEETING, "p", '[{"name":"create_calendar_event","arguments":{"title":"Lunch with Sam","datetime":"2025-06-05T12:00:00"}}]',
            Generation([1], n_generated=2, no_eos=False), target_format="json_v2",
        ),
        # Output that ran to the end of the window: one good call, then a cut-off second one.
        prediction_record(
            TWO_CALLS, "p", '[{"name":"turn_on_flashlight","arguments":{}},{"name":"open_wi',
            Generation([1], n_generated=7, no_eos=True), target_format="json_v2",
        ),
    ]

    metrics = score_predictions(rows, target_format="json_v2")

    assert eval_row(rows[1], target_format="json_v2").no_eos is True

    assert metrics["summary"]["n"] == 2
    assert metrics["summary"]["exact_call"] == 0.5
    assert metrics["summary"]["no_eos_rate"] == 0.5
    assert metrics["summary"]["call_recall"] == pytest.approx(2 / 3)
    assert metrics["by_tag"]["single"]["exact_call"] == 1.0
    assert metrics["by_tag"]["multi"]["exact_call"] == 0.0
    assert metrics["by_tag"]["relative_only_date"]["n"] == 1


def test_write_eval_outputs_writes_one_json_line_per_record_and_indented_metrics(tmp_path):
    from babyactionlm.evaluate_v2 import write_eval_outputs

    out = tmp_path / "run" / "best" / "eval"
    write_eval_outputs(out, [{"id": "a", "raw_output": "Café"}, {"id": "b"}], {"run": "r", "summary": {"n": 2}})

    # Text mode, as before: the lines end in the platform's newline; non-ASCII stays as it is (UTF-8).
    predictions = '{"id": "a", "raw_output": "Café"}\n{"id": "b"}\n'
    metrics = '{\n  "run": "r",\n  "summary": {\n    "n": 2\n  }\n}'
    assert (out / "predictions.jsonl").read_bytes() == predictions.replace("\n", os.linesep).encode("utf-8")
    assert (out / "metrics.json").read_bytes() == metrics.replace("\n", os.linesep).encode("utf-8")
