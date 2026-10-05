"""Parity: the teaching file's inline attention and src/attention.py must
compute the same thing. This pins the duplication the repo accepts — if one
copy drifts, this test fails before a report trains on diverging code.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step03_attention  # noqa: E402  (safe: training runs under main())
from src.attention import CausalSelfAttention as Canonical  # noqa: E402


def test_teaching_copy_and_library_module_compute_identically():
    torch.manual_seed(0)
    teaching = step03_attention.CausalSelfAttention(
        step03_attention.N_EMBD, step03_attention.D_HEAD)
    library = Canonical(step03_attention.N_EMBD, step03_attention.D_HEAD)
    library.load_state_dict(teaching.state_dict())  # same parameter names

    x = torch.randn(3, 9, step03_attention.N_EMBD)
    assert torch.allclose(teaching(x), library(x), atol=1e-6)


def test_library_attention_fits_into_the_teaching_lm():
    """The canonical module can replace the inline one without changes."""
    torch.manual_seed(1)
    lm = step03_attention.AttentionLM(vocab_size=20)
    lm.attn = Canonical(step03_attention.N_EMBD, step03_attention.D_HEAD)
    lm.attn.load_state_dict(
        step03_attention.CausalSelfAttention(
            step03_attention.N_EMBD, step03_attention.D_HEAD).state_dict())
    logits = lm(torch.randint(0, 20, (2, 5)))
    assert logits.shape == (2, 5, 20)
    assert torch.isfinite(logits).all()
