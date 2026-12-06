"""RoPE: relative-position property + mechanics of the rotation."""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.rope import apply_rope, rope_cache, rotate_half  # noqa: E402


def test_rotation_preserves_norms():
    x = torch.randn(2, 3, 6, 8)
    cos, sin = rope_cache(6, 8)
    rotated = apply_rope(x, cos, sin)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_score_depends_only_on_relative_offset():
    """The RoPE headline claim: q_m · k_n is a function of m - n alone."""
    torch.manual_seed(0)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 1, 8)
    cos, sin = rope_cache(10, 8)

    def score(m, n):
        qm = apply_rope(q[:, :, m:m + 1], cos[:, m:m + 1], sin[:, m:m + 1])
        kn = apply_rope(k[:, :, n:n + 1], cos[:, n:n + 1], sin[:, n:n + 1])
        return (qm * kn).sum().item()

    for shift in (0, 3, 6):
        assert abs(score(2 + shift, 1 + shift) - score(2, 1)) < 1e-5


def test_position_zero_is_identity():
    x = torch.randn(1, 2, 1, 8)
    cos, sin = rope_cache(4, 8)
    assert torch.allclose(apply_rope(x, cos[:, :, :1], sin[:, :, :1]),
                          x, atol=1e-6)


def test_rotate_half_is_involution_up_to_sign():
    x = torch.randn(1, 1, 1, 6)
    assert torch.allclose(rotate_half(rotate_half(x)), -x, atol=1e-6)
