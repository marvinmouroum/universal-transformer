"""Property tests for src/tokenizer.py — Sennrich 2016, executable form."""

import sys
import pathlib
from collections import Counter

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.tokenizer import BPETokenizer, _merge  # noqa: E402

TEXT = ("To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n" * 40)


def test_roundtrip_on_the_training_text():
    tok = BPETokenizer.train(TEXT, vocab_size=90)
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_vocab_size_and_merge_count_are_exact():
    tok = BPETokenizer.train(TEXT, vocab_size=90)
    assert tok.vocab_size == 90
    assert len(tok.merges) == 90 - len(set(TEXT))


def test_first_merge_is_the_most_frequent_char_pair():
    best, _ = Counter(zip(TEXT, TEXT[1:])).most_common(1)[0]
    tok = BPETokenizer.train(TEXT, vocab_size=80)
    assert tok.itos[tok.merges[0][0][0]] == best[0]
    assert tok.itos[tok.merges[0][0][1]] == best[1]
    assert tok.itos[tok.merges[0][1]] == best[0] + best[1]


def test_every_merged_id_decodes_to_the_pair_it_built():
    tok = BPETokenizer.train(TEXT, vocab_size=120)
    for (a, b), new in tok.merges:
        assert tok.itos[new] == tok.itos[a] + tok.itos[b]


def test_merge_is_non_overlapping_left_to_right():
    assert _merge([1, 1, 1], (1, 1), 9) == [9, 1]
    assert _merge([0, 1, 2, 2], (1, 2), 9) == [0, 9, 2]
    assert _merge([1, 2, 1, 2], (1, 2), 9) == [9, 9]


def test_more_merges_never_lengthen_the_training_encoding():
    small = BPETokenizer.train(TEXT, vocab_size=80)
    big = BPETokenizer.train(TEXT, vocab_size=120)
    assert len(big.encode(TEXT)) <= len(small.encode(TEXT)) < len(TEXT)


def test_vocabulary_demand_beyond_the_text_stops_early_not_kaboom():
    """Degenerate text: every pair eventually merged away — train must
    stop gracefully (vocab_size is an upper bound), not crash."""
    tok = BPETokenizer.train(TEXT, vocab_size=10 ** 6)
    assert tok.vocab_size < 10 ** 6
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_training_is_deterministic():
    assert (BPETokenizer.train(TEXT, 90).merges
            == BPETokenizer.train(TEXT, 90).merges)


def test_encode_is_alphabet_bound():
    tok = BPETokenizer.train(TEXT, vocab_size=80)
    with pytest.raises(KeyError):
        tok.encode("grüße aus wien")  # ü, ß never seen in training


def test_decode_of_unknown_id_raises_cleanly():
    tok = BPETokenizer.train(TEXT, vocab_size=80)
    with pytest.raises(KeyError):
        tok.decode([10 ** 6])
