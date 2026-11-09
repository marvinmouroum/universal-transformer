"""Property tests for src/data.py."""

import sys
import pathlib

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data import CharData, TokenData, load_text  # noqa: E402

TEXT = "hallo welt. hallo again!" * 20


def test_vocab_covers_exactly_the_distinct_characters():
    data = CharData(TEXT, device="cpu")
    assert data.vocab_size == len(set(TEXT))


def test_encode_decode_roundtrip():
    data = CharData(TEXT, device="cpu")
    sample = "hallo welt."
    assert data.decode(data.encode(sample)) == sample


def test_split_is_90_10_with_no_overlap_or_gap():
    data = CharData(TEXT, device="cpu", split=0.9)
    total = len(data.train) + len(data.val)
    assert total == len(TEXT)
    assert len(data.val) == len(TEXT) - int(0.9 * len(TEXT))


def test_batch_targets_are_inputs_shifted_by_one():
    data = CharData(TEXT, device="cpu")
    x, y = data.batch(data.train, block_size=4, batch_size=32)
    assert x.shape == (32, 4) and y.shape == (32, 4)
    # y starts one position later than x, so y[:, k] == x[:, k+1]
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert (x >= 0).all() and (x < data.vocab_size).all()


def test_batch_windows_fit_even_at_max_block_size():
    data = CharData(TEXT, device="cpu")
    x, y = data.batch(data.val, block_size=len(data.val) - 1, batch_size=8)
    assert x.shape == (8, len(data.val) - 1)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_load_text_falls_back_when_offline(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.CACHE", tmp_path / "missing.txt")
    assert "To be, or not to be" in load_text(url="http://127.0.0.1:9/x", timeout=1)


def test_token_data_batches_any_preencoded_ids():
    data = TokenData(list(range(10)) * 5, device="cpu", split=0.9)
    x, y = data.batch(data.train, block_size=4, batch_size=8)
    assert x.shape == (8, 4) and y.shape == (8, 4)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_token_data_vocab_size_is_max_id_plus_one():
    data = TokenData([0, 1, 2, 199], device="cpu")
    assert data.vocab_size == 200


def test_chardata_is_tokendata_with_a_char_tokenizer_on_top():
    char = CharData(TEXT, device="cpu")
    assert isinstance(char, TokenData)
    assert char.vocab_size == len(set(TEXT))


def test_batch_rejects_sources_shorter_than_block_size():
    data = TokenData(list(range(10)), device="cpu")
    with pytest.raises(ValueError, match="block_size"):
        data.batch(data.train, block_size=32)


def test_load_text_prefers_the_cache(tmp_path, monkeypatch):
    cache = tmp_path / "corpus.txt"
    cache.write_text("cached corpus", encoding="utf-8")
    monkeypatch.setattr("src.data.CACHE", cache)
    assert load_text(url="http://127.0.0.1:9/x", timeout=1) == "cached corpus"
