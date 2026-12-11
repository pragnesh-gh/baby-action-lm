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


def test_train_blocks_are_trimmed_to_whole_optimizer_steps():
    # Ticket 11: the Trainer (4.51) sizes an epoch's last partial accumulation step from the sample count,
    # not the batch count, so steps per epoch drift by corpus size (new B: 323 steps over 1294 batches; the
    # 8100-step run ended at epoch 25.08). Keeping a multiple of batch x accumulation makes every epoch whole.
    assert pretrain.whole_step_blocks(n_blocks=1003, batch_size=8, grad_accum=4) == 992  # new A: 31 steps
    assert pretrain.whole_step_blocks(n_blocks=10345, batch_size=8, grad_accum=4) == 10336  # new B: 323 steps
    assert pretrain.whole_step_blocks(n_blocks=1024, batch_size=8, grad_accum=4) == 1024
    # 1023 blocks = 127 full batches and one of 7: the last step is partial, so it is dropped.
    assert pretrain.whole_step_blocks(n_blocks=1023, batch_size=8, grad_accum=4) == 992
    for n_blocks in range(200):
        kept = pretrain.whole_step_blocks(n_blocks, batch_size=8, grad_accum=4)
        assert kept % 32 == 0 and n_blocks - 32 < kept <= n_blocks, n_blocks


def test_run_ends_exactly_on_its_last_epoch_with_whole_optimizer_steps(tmp_path):
    import json

    corpus = tmp_path / "tiny.txt"
    corpus.write_text("\n\n".join(f"a short paragraph about cats and dogs number {i}." for i in range(300)), encoding="utf-8")
    out = tmp_path / "run"

    pretrain.main(["--corpus", str(corpus), "--tokenizer-dir", str(TOKENIZER_DIR), "--output-dir", str(out),
                   "--val-fraction", "0.2", "--batch-size", "1", "--grad-accum", "4", "--warmup-steps", "0",
                   "--epochs", "2", "--snapshot-epochs", "2", "--cpu"])

    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["data"]["packed_train_blocks"] == 7  # this corpus packs to 7 blocks: 3 dropped
    assert prov["data"]["train_blocks"] == 4
    assert prov["training"]["optimizer_steps"] == 2  # 1 step per epoch
    assert prov["final_validation"]["epoch"] == 2
    assert (out / "snapshots" / "epoch_02" / "config.json").exists()


def test_rows_become_text_with_newline_paragraph_breaks_and_end_of_text_between_documents():
    # Ticket 11 amendment (G11-4): the notebook packed rows with no separator, gluing paragraphs
    # ("room.The door"), never showing the newline token the fine-tuning prompts use, and training
    # document file names as text. Paragraph -> text + "\n"; document marker -> <|endoftext|>.
    rows = ["<|doc|> pg1.clean", "", "First paragraph.", "", "Second paragraph.", "<|doc|> pg2.clean", "", "Third."]

    text = "".join(pretrain.training_text(row) for row in rows)

    assert text == "<|endoftext|>First paragraph.\nSecond paragraph.\n<|endoftext|>Third.\n"


def test_packed_training_text_keeps_newlines_and_document_boundaries_as_tokens():
    tok = _tokenizer()
    rows = ["<|doc|> pg1.clean", "", "It was late.", "", "The door opened."]

    ids = tok([pretrain.training_text(r) for r in rows], return_attention_mask=False)["input_ids"]
    flat = sum(ids, [])

    assert flat[0] == tok.convert_tokens_to_ids("<|endoftext|>")
    assert tok.decode(flat) == "<|endoftext|>It was late.\nThe door opened.\n"
    assert "pg1" not in tok.decode(flat)
