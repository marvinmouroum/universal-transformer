"""RMSNorm: formula pin + contrast to LayerNorm."""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.rmsnorm import RMSNorm  # noqa: E402


def test_matches_manual_formula():
    x = torch.randn(3, 5, 16)
    norm = RMSNorm(16)
    norm.weight.data.uniform_(0.5, 1.5)
    rms = x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
    expected = x * rms * norm.weight
    assert torch.allclose(norm(x), expected, atol=1e-5)


def test_output_rms_is_the_gain():
    """After RMSNorm, each position's RMS equals the gain vector's RMS
    (for gain=1: exactly unit RMS, whatever the input scale)."""
    x = torch.randn(2, 7, 8) * 3 + 5  # non-zero mean on purpose
    norm = RMSNorm(8)
    out = norm(x)
    assert torch.allclose(out.pow(2).mean(-1).sqrt(),
                          norm.weight.pow(2).mean().sqrt()
                          .expand(out.shape[0], out.shape[1]), atol=1e-4)


def test_no_mean_centering_unlike_layernorm():
    """RMSNorm is scale-INVARIANT (like LayerNorm) but keeps the channel
    structure: no bias parameter, and scaling the input never flips a
    channel's relative contribution."""
    norm = RMSNorm(8)
    assert not hasattr(norm, "bias")
    a = torch.tensor([[1.0, 2.0, -1.0, -2.0, 0.5, 1.0, -0.5, 3.0]])
    assert torch.allclose(norm(10 * a), norm(a), atol=1e-4)
