"""Canonical RoPE — Rotary Position Embeddings (Su et al. 2021, "RoFormer").

Instead of ADDING a position vector to the token embedding (Vaswani 2017,
Eq. 5 / learned pos), RoPE rotates each head's Q and K vectors by an angle
that grows with the position index. A score q_m · k_n then depends only on
the RELATIVE offset m - n: rotating both vectors preserves the dot product
of the offset between them, so attention stays translation-equivariant —
decay is learned, absolute indices never enter the model.

Each pair of head dimensions (x_{2i}, x_{2i+1}) is a 2-D vector rotated by
m * theta_i with theta_i = 10000^(-2i/d) — the geometric series of Eq. 5's
sinusoids reused as rotation frequencies, from fast (low dims, fine local
resolution) to slow (high dims, long-range).
"""

import torch


def rope_cache(seq_len, d_head, device="cpu", base=10000.0):
    """cos/sin tables: (1, seq_len, 1, d_head) each, broadcast-ready."""

    inv_freq = 1.0 / base ** (torch.arange(0, d_head, 2, device=device)
                              .float() / d_head)          # theta_i
    t = torch.arange(seq_len, device=device).float()      # position m
    angles = torch.outer(t, inv_freq)                     # m * theta_i
    # GPT-NeoX split-halves layout: pairs are (x_i, x_{i+d/2}), so each
    # frequency covers BOTH halves — duplicate, don't interleave.
    angles = torch.cat((angles, angles), dim=-1)          # (T, d_head)
    return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]


def rotate_half(x):
    """(x1, x2, …, x_d) -> (-x_{d/2+1}, …, -x_d, x1, …, x_{d/2})."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x, cos, sin):
    """Rotate x (B, h, T, d_head) by position. Pairs are the split-halves
    layout (GPT-NeoX convention): rotating (x_i, x_{i+d/2}) by theta_i.
    cos/sin may be cached for a LONGER context — sliced to T here."""
    cos, sin = cos[:, :, :x.size(2)], sin[:, :, :x.size(2)]
    return x * cos + rotate_half(x) * sin
