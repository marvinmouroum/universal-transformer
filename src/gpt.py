"""Canonical decoder-only GPT: the assembled stack (Vaswani 2017, §3.1).

Token + positional embeddings -> n_layer pre-LN blocks -> final LayerNorm
-> LM head. The four hyperparameters (n_layer, n_head, n_embd,
block_size) fully determine the shape; `generate` adds the two decoding
knobs the teaching file introduces — temperature (softmax sharpening)
and top-k (candidate truncation), both off at their neutral values
temperature=1.0, top_k=None.

Deviations from the paper, documented in PAPER_REVIEW.md: pre-LN plus a
final LayerNorm (GPT-2 recipe) instead of the 2017 post-LN form, learned
positional embeddings (GPT) instead of Eq. 5's sinusoids, and a plain
AdamW constant-lr loop instead of Eq. 6's warmup schedule — all compared
against the paper variants in the step reports.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.block import Block
from src.positional import LearnedPositionalEmbedding


class GPT(nn.Module):
    """A complete language model from four hyperparameters + vocab size."""

    def __init__(self, vocab_size, n_layer, n_head, n_embd, block_size,
                 dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = LearnedPositionalEmbedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            Block(n_embd, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, cache=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1),
                                                  device=idx.device))
        for i, block in enumerate(self.blocks):
            x = block(x, cache, i)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=1.0, top_k=None):
        """Sample n_new tokens; context cropped to block_size each step."""
        for _ in range(n_new):
            logits = self(idx[:, -self.block_size:])[:, -1]
            if top_k is not None:
                kth = logits.topk(top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
