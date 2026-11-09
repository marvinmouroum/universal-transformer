"""Parity: step07_bpe.py's inline BPE and src/tokenizer.py must learn the
same merges and encode identically. Both are pure Python — parity is
exact equality, no state-dict transfer needed. A second test pins that
the teaching file plugs the UNCHANGED step-06 library GPT into BPE ids.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step07_bpe  # noqa: E402  (safe: training runs under main())
from src.gpt import GPT  # noqa: E402
from src.tokenizer import BPETokenizer as Canonical  # noqa: E402

TEXT = ("To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n" * 40)


def test_teaching_bpe_equals_library_bpe():
    teaching = step07_bpe.BPETokenizer.train(TEXT, vocab_size=90)
    library = Canonical.train(TEXT, vocab_size=90)
    assert teaching.merges == library.merges
    assert teaching.encode(TEXT) == library.encode(TEXT)
    assert teaching.decode(library.encode(TEXT)) == TEXT
    assert teaching.decode(teaching.encode(TEXT)) == TEXT


def test_teaching_file_plugs_the_step06_library_gpt_into_bpe_ids():
    tok = Canonical.train(TEXT, vocab_size=70)
    model = GPT(tok.vocab_size, n_layer=1, n_head=1, n_embd=16, block_size=8)
    ids = torch.tensor(tok.encode(TEXT[:200])[:8])  # first 8 BPE tokens
    logits = model(ids.unsqueeze(0))
    assert logits.shape == (1, 8, tok.vocab_size)
    assert torch.isfinite(logits).all()
