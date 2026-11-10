"""SwiGLU: gated form + the 8/3x param match against a classic 4x FFN."""

import sys
import pathlib

import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.swiglu import SwiGLU  # noqa: E402


def test_matches_manual_gated_formula():
    x = torch.randn(4, 32)
    m = SwiGLU(32)
    hidden = int(8 / 3 * 32)
    assert m.gate.out_features == hidden == m.up.out_features
    gate = torch.nn.functional.silu(m.gate(x))
    assert torch.allclose(m(x), m.down(gate * m.up(x)), atol=1e-5)


def test_param_matched_against_classic_4x_ffn():
    n = 128
    classic = nn.Sequential(nn.Linear(n, 4 * n), nn.Linear(4 * n, n))
    got = sum(p.numel() for p in SwiGLU(n).parameters())
    want = sum(p.numel() for p in classic.parameters())
    # 3·n·(8/3)n = 2n² vs. 2·n·4n = 2n²; the residual gap is the two
    # classic biases (SwiGLU has none) plus int() rounding of 8/3.
    assert abs(got - want) <= 6 * n


def test_gate_can_shut_the_mlp_off():
    """With a zero gate projection, silu(0) = 0 blocks the `up` path
    completely — the whole block output collapses to zero."""
    m = SwiGLU(8)
    m.gate.weight.data.zero_()   # gate input 0 -> silu(0) = 0
    out = m(torch.randn(2, 8))
    assert out.abs().max() == 0.0
