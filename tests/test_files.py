import hashlib

import pytest

from babyactionlm.files import read_jsonl, sha256_file, write_csv


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    data = bytes(range(256)) * 5000  # more than one 1 MiB block
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"b": "ü"}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"a": 1}, {"b": "ü"}]


def test_write_csv_uses_given_columns_and_makes_the_folder(tmp_path):
    path = tmp_path / "sub" / "out.csv"
    write_csv(path, [{"b": 2, "a": 1, "extra": 9}, {"a": None}], columns=["a", "b"], extrasaction="ignore")
    assert path.read_bytes() == b"a,b\r\n1,2\r\n,\r\n"


def test_write_csv_refuses_a_key_that_is_not_a_column_by_default(tmp_path):
    with pytest.raises(ValueError, match="extra"):
        write_csv(tmp_path / "out.csv", [{"a": 1, "extra": 9}], columns=["a"])


def test_write_csv_takes_columns_from_the_first_row(tmp_path):
    path = tmp_path / "out.csv"
    write_csv(path, iter([{"x": "ü", "y": 1.5}]))
    assert path.read_text(encoding="utf-8") == "x,y\nü,1.5\n"
