"""Fixed-depth, decoder-only adaptation of Universal Transformers §2.1."""

import torch
import torch.nn as nn

from src.block import Block
from src.positional import LearnedPositionalEmbedding


class UniversalGPT(nn.Module):
    """Apply one causal pre-LN block repeatedly, optionally with depth signals.

    Token positions enter once (as in GPT); each depth vector broadcasts over
    all token positions. ``max_steps`` fixes table capacity independently of
    unroll depth. No cross-attention, ACT, or recurrent KV cache.
    """

    def __init__(self, vocab_size, n_steps, n_head, n_embd, block_size,
                 dropout=0.0, *, step_encoding=True, max_steps=8):
        super().__init__()
        if not 1 <= n_steps <= max_steps:
            raise ValueError("n_steps must be between 1 and max_steps")
        self.n_steps = n_steps
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = LearnedPositionalEmbedding(block_size, n_embd)
        self.block = Block(n_embd, n_head, dropout)
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        self.step = nn.Embedding(max_steps, n_embd) if step_encoding else None

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for t in range(self.n_steps):
            if self.step is not None:
                x = x + self.step.weight[t]
            x = self.block(x)
        return self.head(self.ln_f(x))
