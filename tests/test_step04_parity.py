"""Parity: the teaching file's per-head-loop attention and the batched
src/multihead.py must compute the same thing. The teaching copy mirrors
Eqs. 2–4 literally (h modules, concat); the library does one batched
projection and a reshape. If either drifts, this test fails first.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step04_multihead  # noqa: E402  (safe: training runs under main())
from src.multihead import MultiHeadAttention as Canonical  # noqa: E402
from src.positional import (  # noqa: E402
    LearnedPositionalEmbedding as CanonicalPositions,
    SinusoidalPositionalEmbedding,
)


def canonical_from_teaching(teaching):
    """Slice the teaching heads' weights into the batched qkv projection."""
    canon = Canonical(step04_multihead.N_EMBD, step04_multihead.N_HEAD)
    C, d = step04_multihead.N_EMBD, step04_multihead.D_HEAD
    with torch.no_grad():
        for i, head in enumerate(teaching.heads):
            canon.qkv.weight[i * d:(i + 1) * d].copy_(head.query.weight)
            canon.qkv.weight[C + i * d:C + (i + 1) * d].copy_(head.key.weight)
            canon.qkv.weight[2 * C + i * d:2 * C + (i + 1) * d].copy_(
                head.value.weight)
        canon.proj.weight.copy_(teaching.proj.weight)
        canon.proj.bias.copy_(teaching.proj.bias)
    return canon


def test_teaching_head_loop_equals_batched_implementation():
    torch.manual_seed(0)
    teaching = step04_multihead.MultiHeadAttention(
        step04_multihead.N_EMBD, step04_multihead.N_HEAD)
    x = torch.randn(3, 9, step04_multihead.N_EMBD)
    assert torch.allclose(teaching(x), canonical_from_teaching(teaching)(x),
                          atol=1e-6)


def test_canonical_modules_slot_into_the_teaching_lm():
    """tok/pos/attn swap without touching anything else in the LM."""
    torch.manual_seed(1)
    lm = step04_multihead.MultiHeadLM(vocab_size=20)
    canon_attn = canonical_from_teaching(lm.attn)
    canon_pos = CanonicalPositions(step04_multihead.BLOCK_SIZE,
                                   step04_multihead.N_EMBD)
    with torch.no_grad():
        canon_pos.table.weight.copy_(lm.pos.weight)
    lm.attn, lm.pos = canon_attn, canon_pos
    logits = lm(torch.randint(0, 20, (2, 5)))
    assert logits.shape == (2, 5, 20)
    assert torch.isfinite(logits).all()


def test_sinusoidal_positions_swap_in_too():
    torch.manual_seed(2)
    lm = step04_multihead.MultiHeadLM(vocab_size=20)
    lm.pos = SinusoidalPositionalEmbedding(
        step04_multihead.BLOCK_SIZE, step04_multihead.N_EMBD)
    logits = lm(torch.randint(0, 20, (2, 5)))
    assert logits.shape == (2, 5, 20)
    assert torch.isfinite(logits).all()
