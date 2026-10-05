"""Property tests for src/positional.py — does the code do what §3.5 says?"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.positional import (  # noqa: E402
    LearnedPositionalEmbedding,
    SinusoidalPositionalEmbedding,
    sinusoidal,
)

torch.manual_seed(13)


def test_sinusoidal_row_zero_is_the_unit_alternation():
    """pos=0: sin(0)=0, cos(0)=1 -> [0, 1, 0, 1, …]."""
    pe = sinusoidal(block_size=8, n_embd=6)
    assert pe.shape == (8, 6)
    assert torch.allclose(pe[0], torch.tensor([0.0, 1.0] * 3))


def test_sinusoidal_matches_eq5_spot_values():
    """PE(k, 2i) = sin(k/10000^(2i/d)), PE(k, 2i+1) = cos(same angle)."""
    d = 8
    pe = sinusoidal(block_size=10, n_embd=d)
    for k in (1, 4, 9):
        for i in (0, 3):
            angle = k / 10000 ** (2 * i / d)
            assert torch.isclose(pe[k, 2 * i], torch.sin(torch.tensor(angle)), atol=1e-6)
            assert torch.isclose(pe[k, 2 * i + 1], torch.cos(torch.tensor(angle)), atol=1e-6)


def test_dot_product_depends_only_on_the_offset():
    """The paper's relative-position claim: PE(pos+k)·PE(pos) is constant
    in pos — only the offset k matters (here shown for k=2)."""
    pe = sinusoidal(block_size=32, n_embd=16)
    dots = (pe[:-2] * pe[2:]).sum(-1)
    assert torch.allclose(dots, dots[0].expand_as(dots), atol=1e-5)


def test_sinusoidal_is_bounded_and_frozen():
    pe = sinusoidal(block_size=64, n_embd=32)
    assert pe.abs().max() <= 1.0 + 1e-6
    assert not pe.requires_grad


def test_learned_positions_broadcast_over_the_batch():
    emb = LearnedPositionalEmbedding(block_size=16, n_embd=8)
    pos = emb(torch.arange(10))
    assert pos.shape == (10, 8)  # (T, C): one vector per position
    mixed = torch.randn(3, 10, 8) + pos  # broadcasts like x = tok + pos
    assert mixed.shape == (3, 10, 8)


def test_learned_positions_differ_between_positions():
    emb = LearnedPositionalEmbedding(block_size=16, n_embd=8)
    assert not torch.allclose(emb.table.weight[0], emb.table.weight[7])


def test_sinusoidal_module_is_a_frozen_drop_in():
    """Same forward contract as the learned variant, zero parameters."""
    emb = SinusoidalPositionalEmbedding(block_size=16, n_embd=8)
    assert emb(torch.arange(6)).shape == (6, 8)
    assert not any(p.requires_grad for p in emb.parameters())
    assert torch.allclose(emb.table, sinusoidal(16, 8))
