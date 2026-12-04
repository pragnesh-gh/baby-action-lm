"""Tests for pretraining/pretrain.py (ticket 10)."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pretrain", REPO / "pretraining" / "pretrain.py")
pretrain = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pretrain)


def _corpus_lines(n_paragraphs: int) -> list[str]:
    lines = ["<|doc|> pg1.clean", ""]
    for i in range(n_paragraphs):
        if i == n_paragraphs // 2:
            lines += ["<|doc|> pg2.clean", ""]
        lines += [f"Paragraph number {i}.", ""]
    return lines


def test_validation_split_holds_out_one_percent_of_paragraphs_deterministically():
    lines = _corpus_lines(1000)

    train, val = pretrain.split_validation(lines, fraction=0.01, seed=42)
    again_train, again_val = pretrain.split_validation(lines, fraction=0.01, seed=42)

    assert len(val) == 10
    assert (train, val) == (again_train, again_val)
    assert set(val).isdisjoint(train)
    assert all(line.startswith("Paragraph number") for line in val)
    # Nothing is lost: doc markers stay in train, every paragraph lands in exactly one split.
    assert "<|doc|> pg1.clean" in train and "<|doc|> pg2.clean" in train
    assert sorted(line for line in train + val if line.startswith("Paragraph")) == sorted(
        f"Paragraph number {i}." for i in range(1000)
    )


def test_validation_split_differs_by_seed_and_keeps_train_order():
    lines = _corpus_lines(1000)

    train, val = pretrain.split_validation(lines, fraction=0.01, seed=42)
    _, other_val = pretrain.split_validation(lines, fraction=0.01, seed=7)

    assert val != other_val
    kept = [line for line in lines if line not in set(val)]
    assert train == kept


TOKENIZER_DIR = REPO / "outputs" / "tokenizer" / "bytebpe8k"


def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_DIR)


def test_model_config_matches_the_old_architecture_at_512_positions():
    tok = _tokenizer()

    config = pretrain.build_config(tok, max_ctx=512)

    # G10-6: the old babyA config.json, except the window and the v2 tokenizer.
    assert config.max_position_embeddings == 512
    assert (config.hidden_size, config.num_hidden_layers, config.num_attention_heads) == (128, 4, 4)
    assert config.intermediate_size == 128
    assert config.rope_theta == 10000.0 and config.rope_scaling is None
    assert config.tie_word_embeddings is False
    assert config.vocab_size == len(tok) == 8000
    assert config.bos_token_id == config.eos_token_id == 0  # <|endoftext|>
    assert config.pad_token_id == 1  # <pad>


def test_group_texts_packs_rows_across_boundaries_into_512_blocks_and_drops_the_remainder():
    rows = [list(range(0, 700)), [], list(range(700, 1100))]

    packed = pretrain.group_texts({"input_ids": rows})

    assert [len(block) for block in packed["input_ids"]] == [512, 512]
    assert packed["input_ids"][0] == list(range(0, 512))
    assert packed["input_ids"][1] == list(range(512, 1024))


def test_tiny_pretrain_run_writes_model_snapshots_validation_curve_and_provenance(tmp_path):
    import hashlib
    import json
    import math

    import pandas as pd

    corpus = tmp_path / "tiny.txt"
    words = "the quick brown fox jumps over the lazy dog while a small model learns to read".split()
    paragraphs = [" ".join(words[i % 7 :] + words[: i % 7]) + f" {i}." for i in range(400)]
    corpus.write_text("<|doc|> pg1.clean\n\n" + "\n\n".join(paragraphs) + "\n", encoding="utf-8")
    out = tmp_path / "run"

    pretrain.main([
        "--corpus", str(corpus), "--tokenizer-dir", str(TOKENIZER_DIR), "--output-dir", str(out),
        "--epochs", "2", "--snapshot-epochs", "1,2", "--val-fraction", "0.2",
        "--batch-size", "2", "--grad-accum", "1", "--warmup-steps", "0", "--cpu",
    ])

    # Base model = final epoch, with its tokenizer, at 512 positions.
    final = out / "final"
    assert json.loads((final / "config.json").read_text())["max_position_embeddings"] == 512
    assert (final / "tokenizer.json").exists()
    assert (out / "snapshots" / "epoch_01" / "config.json").exists()
    assert (out / "snapshots" / "epoch_02" / "config.json").exists()

    # Held-out split written next to the run and disjoint from train.
    val_lines = [l for l in (out / "data" / "validation.txt").read_text(encoding="utf-8").splitlines() if l]
    train_text = (out / "data" / "train.txt").read_text(encoding="utf-8")
    assert len(val_lines) == 80
    assert not any(f"\n{line}\n" in f"\n{train_text}" for line in val_lines)

    # Validation loss and perplexity, once per epoch.
    curve = pd.read_csv(out / "logs" / "validation.csv")
    assert list(curve["epoch"]) == [1, 2]
    assert all(math.isclose(p, math.exp(l), rel_tol=1e-6) for p, l in zip(curve["perplexity"], curve["eval_loss"]))
    assert (out / "logs" / "losses.csv").exists()

    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["corpus"]["sha256"] == hashlib.sha256(corpus.read_bytes()).hexdigest()
    assert prov["tokenizer"]["sha256"] == hashlib.sha256((TOKENIZER_DIR / "tokenizer.json").read_bytes()).hexdigest()
    assert prov["split"] == {"seed": 42, "fraction": 0.2, "train_paragraphs": 320, "validation_paragraphs": 80}
    assert prov["model_config"]["tie_word_embeddings"] is False
    assert prov["training"]["precision"] == "fp32"
    assert prov["training"]["tokens_per_optimizer_step"] == 2 * 1 * 512
    assert prov["original_notebook"]["context_length"] == 128
    assert prov["environment"]["torch"]
    assert prov["final_validation"]["epoch"] == 2


def test_rerun_into_a_run_dir_with_different_settings_refuses_to_resume(tmp_path):
    import pytest

    corpus = tmp_path / "tiny.txt"
    corpus.write_text("\n\n".join(f"a short paragraph about cats and dogs number {i}." for i in range(300)), encoding="utf-8")
    out = tmp_path / "run"
    common = ["--corpus", str(corpus), "--tokenizer-dir", str(TOKENIZER_DIR), "--output-dir", str(out),
              "--val-fraction", "0.2", "--batch-size", "2", "--grad-accum", "1", "--warmup-steps", "0", "--cpu"]
    pretrain.main(common + ["--epochs", "1", "--snapshot-epochs", "1"])

    with pytest.raises(ValueError, match="different settings"):
        pretrain.main(common + ["--epochs", "2", "--snapshot-epochs", "1"])
