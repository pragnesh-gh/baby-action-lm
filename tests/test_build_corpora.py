"""The download cache of the corpus build (scripts/build_corpora.py)."""

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("build_corpora", Path(__file__).parents[1] / "scripts" / "build_corpora.py")
assert SPEC is not None and SPEC.loader is not None
build_corpora = importlib.util.module_from_spec(SPEC)
sys.modules["build_corpora"] = build_corpora  # the dataclasses look up their module
SPEC.loader.exec_module(build_corpora)


def test_a_failed_fineweb_stream_leaves_no_empty_cache_file(tmp_path, monkeypatch):
    # An empty pool file would be read as a finished download on the next run.
    class Stream:
        def shuffle(self, **kwargs):
            raise ConnectionError("no network")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: Stream()))
    monkeypatch.setattr(build_corpora, "CACHE", tmp_path / "cache")

    with pytest.raises(ConnectionError):
        build_corpora.fineweb_edu()
    assert not (tmp_path / "cache" / "fineweb_edu_pool.jsonl").exists()


def test_fetch_returns_the_cached_bytes_and_their_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(build_corpora, "CACHE", tmp_path)
    (tmp_path / "book.txt").write_bytes(b"a cached book\r\n")

    data, digest = build_corpora.fetch("https://example.invalid/book.txt", "book.txt")

    assert data == b"a cached book\r\n"
    assert digest == hashlib.sha256(data).hexdigest()
