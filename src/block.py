"""Canonical Transformer block (Vaswani 2017, §3.1, §3.3).

The standard unit: position-wise MLP after attention, each sublayer wrapped
in a residual connection + LayerNorm.

Deviation from the paper, documented in PAPER_REVIEW.md: we use GPT's
PRE-LN form `x + Sublayer(LayerNorm(x))` plus one final LayerNorm before
the LM head, not the paper's 2017 post-LN `LayerNorm(x + Sublayer(x))`.
Pre-LN keeps the residual stream clean from layer 0 to N and trains
stably without a warmup schedule; the step report compares both.
"""

import torch
import torch.nn as nn

from src.multihead import MultiHeadAttention


class Block(nn.Module):
    """Pre-LN block: attention stream, then per-position MLP stream."""

    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # §3.3: position-wise, inner 4x
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x, cache=None, layer_idx=0, mask=None):
        # mask (step 09): explicit attention mask override — padding-only
        # for the bidirectional encoder stack, causal | padding for the
        # decoder. Default None keeps the causal self-attention of 04-08.
        x = x + self.attn(self.ln1(x), cache, layer_idx, mask)
        x = x + self.mlp(self.ln2(x))
        return x
