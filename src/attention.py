"""Canonical single-head causal self-attention.

Grounded in Vaswani et al. 2017, §3.2.1, Eq. 1:

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Deviation from the paper, documented in PAPER_REVIEW.md: decoder-style
causal masking is applied to the scores BEFORE the softmax, so no position
can attend to the future. Positional encodings are intentionally absent —
they are introduced and compared in step 04.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(seq_len, device):
    """True where attention is FORBIDDEN: strictly upper triangle."""
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
        diagonal=1,
    )


def scaled_dot_product_attention(q, k, v, mask=None):
    """Eq. 1. q, k, v: (B, T, D). Optional bool mask: True = forbidden.

    Returns (output, weights): output (B, T, D), weights (B, T, T) with each
    row summing to 1 and zeros where the mask was True.
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / d_k ** 0.5
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights


class CausalSelfAttention(nn.Module):
    """One attention head: Q/K/V projections + Eq. 1 with a causal mask."""

    def __init__(self, n_embd, d_head):
        super().__init__()
        self.query = nn.Linear(n_embd, d_head, bias=False)
        self.key = nn.Linear(n_embd, d_head, bias=False)
        self.value = nn.Linear(n_embd, d_head, bias=False)

    def project(self, x):
        return self.query(x), self.key(x), self.value(x)

    def forward(self, x):
        q, k, v = self.project(x)
        mask = causal_mask(x.size(-2), x.device)
        return scaled_dot_product_attention(q, k, v, mask)[0]
