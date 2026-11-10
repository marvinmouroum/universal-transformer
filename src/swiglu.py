"""Canonical SwiGLU MLP (Shazeer 2020, "GLU Variants Improve Transformer").

    SwiGLU(x) = (Swish_1(x W_gate) ⊙ x W_up) W_down,  Swish_1 = x·sigmoid(x)

vs. the 2017 position-wise MLP (Vaswani §3.3, Eq. 2's FFN):

    FFN(x) = max(0, x W1 + b1) W2 + b2        (ours: GELU, pre-LN block)

The gated form multiplies two information paths — one squashed by the
Swish nonlinearity (the "gate", deciding what passes) and one linear
(the value that passes) — instead of one fixed pointwise nonlinearity.
Three matrices instead of two, so the inner width shrinks from 4× to
~8/3× to keep the parameter count matched: 3 · n · (8/3)n = 2 · n · 4n.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """Gate-and-value MLP, param-matched to a classic 4x FFN."""

    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        hidden = int(8 / 3 * n_embd)  # Llama-style param match vs. 4x
        self.gate = nn.Linear(n_embd, hidden, bias=False)
        self.up = nn.Linear(n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, n_embd, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.down(self.drop(F.silu(self.gate(x)) * self.up(x)))
