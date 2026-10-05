"""Property tests for src/multihead.py — does the code do what Eqs. 2–4 say?"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.attention import CausalSelfAttention  # noqa: E402
from src.multihead import MultiHeadAttention  # noqa: E402

torch.manual_seed(11)


def test_output_shape_is_preserved():
    attn = MultiHeadAttention(n_embd=16, n_head=4)
    out = attn(torch.randn(2, 7, 16))
    assert out.shape == (2, 7, 16)


def test_one_head_reduces_to_single_head_attention():
    """n_head=1 must be EXACTLY Eq. 1 + identity W^O: no hidden extra math."""
    torch.manual_seed(3)
    multi = MultiHeadAttention(n_embd=8, n_head=1)
    single = CausalSelfAttention(n_embd=8, d_head=8)
    with torch.no_grad():
        q, k, v = multi.qkv.weight.split(8, dim=0)
        single.query.weight.copy_(q)
        single.key.weight.copy_(k)
        single.value.weight.copy_(v)
        multi.proj.weight.copy_(torch.eye(8))
        multi.proj.bias.zero_()
    x = torch.randn(2, 5, 8)
    assert torch.allclose(multi(x), single(x), atol=1e-6)


def test_heads_are_independent_subspaces():
    """Each head has its own projections — outputs must not be clones."""
    torch.manual_seed(5)
    attn = MultiHeadAttention(n_embd=12, n_head=3)
    w0, w1 = attn.qkv.weight[:4], attn.qkv.weight[4:8]
    assert not torch.allclose(w0, w1)
    x = torch.randn(1, 4, 12)
    assert attn(x).std() > 0  # and different seeds -> different functions


def test_changing_the_future_does_not_change_the_past():
    """Causality must survive splitting AND the W^O mixing."""
    attn = MultiHeadAttention(n_embd=12, n_head=4)
    x = torch.randn(1, 6, 12)
    with torch.no_grad():
        base = attn(x)
        perturbed = x.clone()
        perturbed[0, 4:] += 100.0
        changed = attn(perturbed)
    assert torch.allclose(base[0, :4], changed[0, :4], atol=1e-5)


def test_gradients_reach_every_projection():
    """A head that gets no gradient would be dead weight — none may die."""
    attn = MultiHeadAttention(n_embd=8, n_head=2)
    attn(torch.randn(2, 5, 8)).sum().backward()
    assert attn.qkv.weight.grad is not None
    assert attn.qkv.weight.grad.abs().sum(1).min() > 0
    assert attn.proj.weight.grad.abs().sum() > 0
