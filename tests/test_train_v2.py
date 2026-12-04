"""Tests for train_v2.load_base_model and evaluate_v2.load_model: old 128-position models at 512 with linear RoPE x4
(ticket 13, G13-1)."""

from pathlib import Path

import pytest
import torch

from babyactionlm.evaluate_v2 import RunSpec, load_model
from babyactionlm.run_dir import RunConfig
from babyactionlm.train_v2 import load_base_model

REPO = Path(__file__).resolve().parents[1]
OLD_A = REPO.parent / "Assignments" / "Main" / "models" / "babyA" / "final" / "final"
ROPE_X4 = {"type": "linear", "factor": 4.0}


def _old_style_model(path: Path) -> Path:
    """Save a tiny Llama shaped like the old base models: trained for 128 positions, no RoPE scaling."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
    )
    LlamaForCausalLM(config).save_pretrained(path)
    return path


def _config(base: Path, rope_scaling=None, **extra) -> RunConfig:
    return RunConfig(
        run_name="t", base_model_dir=str(base), target_format="func_v1", train_seed=1,
        learning_rate=1e-3, rope_scaling=rope_scaling, **extra,
    )


def _spec(checkpoint: Path, config: RunConfig) -> RunSpec:
    return RunSpec(name="t", checkpoint_name=checkpoint.name, checkpoint_dir=checkpoint, config=config)


def _forward_512(model) -> torch.Tensor:
    input_ids = torch.randint(0, model.config.vocab_size, (1, 512))
    with torch.no_grad():
        return model(input_ids=input_ids).logits


def test_old_model_with_linear_rope_x4_covers_512_positions(tmp_path):
    base = _old_style_model(tmp_path / "old")

    model = load_base_model(_config(base, ROPE_X4))

    assert model.config.max_position_embeddings == 512
    assert model.dtype == torch.float32
    # Linear position interpolation: every rotary frequency is divided by the factor,
    # so position 512 lands where position 128 was during pretraining.
    unscaled = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, unscaled / 4)
    logits = _forward_512(model)
    assert logits.shape == (1, 512, 64)
    assert torch.isfinite(logits).all()


def test_eval_loads_a_checkpoint_of_the_run_with_the_runs_rope_scaling(tmp_path):
    base = _old_style_model(tmp_path / "old")
    trained = load_base_model(_config(base, ROPE_X4))
    with torch.no_grad():
        trained.lm_head.weight.add_(1.0)  # stands in for fine-tuning
    trained.save_pretrained(tmp_path / "epoch_03")

    model = load_model(_spec(tmp_path / "epoch_03", _config(base, ROPE_X4)))

    assert model.config.max_position_embeddings == 512
    assert model.config.rope_scaling["factor"] == 4.0
    torch.testing.assert_close(model.lm_head.weight, trained.lm_head.weight)


def test_eval_uses_its_own_512_window_not_the_runs_max_length(tmp_path):
    base = _old_style_model(tmp_path / "old")

    # The eval window is 512 whatever max_length the run trained with.
    with pytest.raises(ValueError, match=r"max_position_embeddings=128 < 512; set rope_scaling in the run's config.yaml"):
        load_model(_spec(base, _config(base, max_length=128)))
    model = load_model(_spec(base, _config(base, ROPE_X4, max_length=128)))
    assert model.config.max_position_embeddings == 512


def test_old_model_without_rope_scaling_is_refused_at_512(tmp_path):
    base = _old_style_model(tmp_path / "old")

    with pytest.raises(ValueError, match="rope_scaling"):
        load_base_model(_config(base))


@pytest.mark.skipif(not OLD_A.exists(), reason="old A checkpoint (Assignments/Main) not present")
def test_real_old_a_checkpoint_runs_a_512_token_forward_pass():
    model = load_base_model(_config(OLD_A, ROPE_X4))

    assert model.config.max_position_embeddings == 512
    assert model.config.rope_scaling["factor"] == 4.0
    logits = _forward_512(model)
    assert logits.shape == (1, 512, model.config.vocab_size)
    assert torch.isfinite(logits).all()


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
