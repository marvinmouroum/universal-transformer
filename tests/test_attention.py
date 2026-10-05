"""Property tests for src/attention.py — does the code do what Eq. 1 says?"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.attention import (  # noqa: E402
    CausalSelfAttention,
    causal_mask,
    scaled_dot_product_attention,
)

torch.manual_seed(7)


def test_causal_mask_is_strict_upper_triangle():
    m = causal_mask(4, "cpu")
    assert m.dtype == torch.bool
    assert m.sum() == 6  # pairs (i, j) with j > i
    assert m[0].tolist() == [False, True, True, True]
    assert m[-1].tolist() == [False, False, False, False]


def test_weights_rows_sum_to_one_and_masked_cells_are_zero():
    q, k, v = (torch.randn(2, 5, 8) for _ in range(3))
    out, weights = scaled_dot_product_attention(q, k, v, causal_mask(5, "cpu"))
    assert out.shape == (2, 5, 8)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 5), atol=1e-6)
    mask = causal_mask(5, "cpu").expand(2, 5, 5)
    assert weights[mask].sum() == 0.0


def test_scores_are_scaled_by_sqrt_d_k():
    """Without scaling, large d_k pushes softmax into saturation."""
    q = torch.randn(1, 3, 512) * 3
    k = torch.randn(1, 3, 512)
    _, unscaled = scaled_dot_product_attention(q, k, torch.randn(1, 3, 512))
    scores_unscaled = q @ k.transpose(-2, -1)
    assert scores_unscaled.abs().max() > 10 * unscaled.max()  # near one-hot


def test_first_position_can_only_see_itself():
    """Row 0 of a causal head must be exactly v(x0): weights = [1, 0, ...]."""
    q, k, v = (torch.randn(1, 4, 6) for _ in range(3))
    _, weights = scaled_dot_product_attention(q, k, v, causal_mask(4, "cpu"))
    assert torch.allclose(weights[0, 0], torch.tensor([1.0, 0, 0, 0]), atol=1e-6)


def test_changing_the_future_does_not_change_the_past():
    """The causal property: outputs at positions <= t never use inputs > t."""
    attn = CausalSelfAttention(n_embd=8, d_head=8)
    x = torch.randn(1, 6, 8)
    with torch.no_grad():
        base = attn(x)
        perturbed = x.clone()
        perturbed[0, 4:] += 100.0  # blow up positions 4 and 5
        changed = attn(perturbed)
    assert torch.allclose(base[0, :4], changed[0, :4], atol=1e-5)


def test_identical_tokens_attend_uniformly():
    """If every key is identical, softmax has no reason to prefer anyone."""
    q = torch.randn(1, 4, 8)
    k = torch.zeros(1, 4, 8)  # all keys equal -> all scores equal
    v = torch.randn(1, 4, 8)
    _, weights = scaled_dot_product_attention(q, k, v, causal_mask(4, "cpu"))
    expected = torch.tensor([[1.0, 0, 0, 0],
                             [0.5, 0.5, 0, 0],
                             [1/3, 1/3, 1/3, 0],
                             [0.25, 0.25, 0.25, 0.25]])
    assert torch.allclose(weights[0], expected, atol=1e-6)
