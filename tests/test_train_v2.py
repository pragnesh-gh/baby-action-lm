"""Tests for train_v2: the rows a run trains on."""

from pathlib import Path

from babyactionlm.run_dir import RunConfig


def _config(base: Path, rope_scaling=None, **extra) -> RunConfig:
    return RunConfig(
        run_name="t", base_model_dir=str(base), target_format="func_v1", train_seed=1,
        learning_rate=1e-3, rope_scaling=rope_scaling, **extra,
    )


def test_training_reads_the_exclusion_list_once_for_both_splits(tmp_path, monkeypatch):
    # Train and validation must come from one snapshot of the list, as before rows_for_run.
    import babyactionlm.preflight as preflight
    import babyactionlm.train_v2 as train_v2
    from babyactionlm.data import to_records

    tools = ("show_map", "send_email", "create_contact", "turn_on_flashlight")
    records = to_records([
        {"metadata": "train", "tools": [], "messages": [
            {"role": "developer", "content": "Current date and time given in YYYY-MM-DDTHH:MM:SS format: "
                                             "2025-06-04T15:29:23\nDay of week is Wednesday\n"},
            {"role": "user", "content": f"{tool} {i}"},
            {"role": "assistant", "tool_calls": [{"function": {"name": tool, "arguments": {}}}]},
        ]}
        for tool in tools for i in range(20)
    ])
    reads = []

    def load_exclusions(path, include_tool_list=False):
        reads.append(path)
        return set() if len(reads) == 1 else {record.id for record in records}  # the list changed on disk

    monkeypatch.setattr(preflight, "load_exclusions", load_exclusions)
    monkeypatch.setattr(train_v2, "load_mobile_actions", lambda: records)
    monkeypatch.setattr(train_v2, "encode_examples", lambda examples, tokenizer, n: [{"text": e.prompt} for e in examples])
    config = _config(tmp_path / "base", exclusions_path=str(tmp_path / "exclusions.json"), runs_root=str(tmp_path))

    train, validation = train_v2._datasets(config, tokenizer=None)

    assert len(reads) == 1
    assert (len(train), len(validation)) == (72, 8)
