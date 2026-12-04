"""Tests for the random-init mode of pretraining/pretrain.py (ticket 11, G11-2: one init per fine-tune seed)."""

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOKENIZER_DIR = REPO / "outputs" / "tokenizer" / "bytebpe8k"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "pretraining" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pretrain = _load("pretrain")


def _random_init(out, seed):
    return pretrain.main(["--random-init", "--seed", str(seed), "--output-dir", str(out),
                          "--tokenizer-dir", str(TOKENIZER_DIR)])


def test_random_init_is_a_loadable_base_model_with_the_pretraining_config_and_seed_provenance(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from babyactionlm.files import sha256_file

    out = tmp_path / "random-init-s2"
    _random_init(out, seed=2)

    # Fine-tuning loads model and tokenizer from the same base_model_dir.
    model = AutoModelForCausalLM.from_pretrained(out)
    tokenizer = AutoTokenizer.from_pretrained(out)
    expected = pretrain.build_config(tokenizer).to_dict()
    actual = model.config.to_dict()
    for key in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                "max_position_embeddings", "rope_theta", "tie_word_embeddings", "bos_token_id", "eos_token_id",
                "pad_token_id"):
        assert actual[key] == expected[key], key

    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["seed"] == 2
    assert prov["trained"] is False
    assert prov["tokenizer"]["sha256"] == sha256_file(TOKENIZER_DIR / "tokenizer.json")
    assert prov["num_parameters"] == model.num_parameters()


def test_same_seed_gives_identical_weights_and_different_seeds_differ(tmp_path):
    from safetensors.torch import load_file

    for name, seed in (("a", 1), ("b", 1), ("c", 3)):
        _random_init(tmp_path / name, seed=seed)
    a, b, c = (load_file(tmp_path / name / "model.safetensors") for name in "abc")

    assert a.keys() == b.keys() == c.keys()
    assert all((a[k] == b[k]).all() for k in a)
    assert not (a["model.embed_tokens.weight"] == c["model.embed_tokens.weight"]).all()


def test_cli_writes_one_untrained_model_dir_for_the_given_seed(tmp_path):
    out = tmp_path / "random-init-s3"
    pretrain.main(["--random-init", "--seed", "3", "--output-dir", str(out), "--tokenizer-dir", str(TOKENIZER_DIR)])

    # The model itself, no run folders (final/, logs/, data/, snapshots/).
    assert sorted(p.name for p in out.iterdir()) == [
        "config.json", "generation_config.json", "model.safetensors", "provenance.json",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
    ]
    assert json.loads((out / "provenance.json").read_text(encoding="utf-8"))["seed"] == 3


def test_random_init_needs_an_explicit_seed(tmp_path):
    with pytest.raises(SystemExit):
        pretrain.main(["--random-init", "--output-dir", str(tmp_path / "out"), "--tokenizer-dir", str(TOKENIZER_DIR)])
    assert not (tmp_path / "out").exists()


def test_a_pretraining_run_still_needs_a_corpus(tmp_path):
    with pytest.raises(SystemExit):
        pretrain.main(["--output-dir", str(tmp_path / "run"), "--tokenizer-dir", str(TOKENIZER_DIR)])
    assert not (tmp_path / "run").exists()
