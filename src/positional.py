"""Positional encodings (Vaswani 2017, §3.5).

Attention (Eq. 1) is permutation-invariant: shuffle the input tokens and the
outputs shuffle with them — ORDER carries no signal. The paper injects it by
adding a position vector to each token embedding. Two variants:

- `LearnedPositionalEmbedding`: one trainable vector per position (GPT-style).
- `SinusoidalPositionalEmbedding`: fixed sin/cos pattern, the paper's Eq. 5 —
  no parameters, and (the paper's argument) relative offsets become linear
  transformations.

Both share one contract: called with position indices, e.g.
`torch.arange(T)`, they return `(T, n_embd)` vectors that broadcast over the
batch — so the LM call site `x = tok(idx) + pos(arange(T))` never changes.
"""

import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    """Trainable PE table, GPT-style. Wraps nn.Embedding under one name
    (`table`) so learned and sinusoidal variants are interchangeable."""

    def __init__(self, block_size, n_embd):
        super().__init__()
        self.table = nn.Embedding(block_size, n_embd)

    def forward(self, positions):
        """positions: (T,) int indices -> (T, n_embd)."""
        return self.table(positions)


def sinusoidal(block_size, n_embd):
    """Eq. 5, as a (block_size, n_embd) constant table.

        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pos = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(n_embd, dtype=torch.float32).unsqueeze(0)
    angle = pos / 10000 ** (2 * (i // 2) / n_embd)  # same angle for 2i, 2i+1
    pe = torch.zeros(block_size, n_embd)
    pe[:, 0::2] = torch.sin(angle[:, 0::2])
    pe[:, 1::2] = torch.cos(angle[:, 1::2])
    return pe


class SinusoidalPositionalEmbedding(nn.Module):
    """The Eq. 5 table as a frozen buffer: drop-in for the learned variant,
    zero parameters."""

    def __init__(self, block_size, n_embd):
        super().__init__()
        self.register_buffer("table", sinusoidal(block_size, n_embd))

    def forward(self, positions):
        """positions: (T,) int indices -> (T, n_embd)."""
        return self.table[positions]


class OffsetSinusoidalPositionalEmbedding(SinusoidalPositionalEmbedding):
    """The same fixed table behind a per-example start position (step 12).
    Universal Transformers (UT v3 §3.4) train algorithmic tasks with
    "positions starting with randomized offsets", so a model cannot solve
    them from absolute positions. Set `offset` to a (B,) LongTensor right
    before the forward pass; `None` starts every row at position 0. The
    table must cover offset plus the longest sequence. No parameters."""

    offset = None

    def forward(self, positions):
        """positions: (T,) -> (T, n_embd), or (B, T, n_embd) when an offset is set."""
        if self.offset is None:
            return self.table[positions]
        return self.table[self.offset[:, None] + positions[None, :]]
