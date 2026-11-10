"""Canonical modern decoder stack — the Llama/GPT-NeoX-style decoder.

This is step 10's assembly of the three modern building blocks, swapped
into the Step 06 stack one-for-one. Everything else is deliberately
identical to src/gpt.py so the A/B in step10_modern.py is a clean
architecture comparison:

    learned pos embedding  ->  none (position lives in RoPE, Eq.-free)
    LayerNorm (Ba 2016)    ->  RMSNorm        (src/rmsnorm.py)
    GELU FFN, inner 4x     ->  SwiGLU, inner 8/3x (src/swiglu.py)
    absolute positions     ->  RoPE on Q/K    (src/rope.py)

Paper-external by design: none of these three appear in Vaswani 2017 or
the Universal Transformer paper — PAPER_REVIEW.md tracks them as an
honest engineering excursion, not a paper claim.
"""

import torch
import torch.nn as nn

from src.attention import causal_mask, scaled_dot_product_attention
from src.rope import apply_rope, rope_cache
from src.rmsnorm import RMSNorm
from src.swiglu import SwiGLU


class ModernAttention(nn.Module):
    """MultiHeadAttention's shape, but RoPE rotates Q/K after projection."""

    def __init__(self, n_embd, n_head, block_size, base=10000.0):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must split evenly into heads"
        self.n_head, self.d_head = n_head, n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        cos, sin = rope_cache(block_size, self.d_head, base=base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, self.d_head).transpose(1, 2)
                   for t in (q, k, v))
        q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos,
                                                             self.sin)
        out, _ = scaled_dot_product_attention(q, k, v,
                                              causal_mask(T, x.device))
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class ModernBlock(nn.Module):
    """Pre-norm block, RMSNorm + SwiGLU instead of LayerNorm + GELU FFN."""

    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.attn = ModernAttention(n_embd, n_head, block_size)
        self.ln2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ModernGPT(nn.Module):
    """tok embedding -> n_layer modern blocks -> final RMSNorm -> logits."""

    def __init__(self, vocab_size, n_layer, n_head, n_embd, block_size,
                 dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList(
            ModernBlock(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer))
        self.ln_f = RMSNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        x = self.tok(idx)  # no positional embedding — RoPE handles position
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=1.0, top_k=None):
        """Sample n_new tokens; context cropped to block_size each step."""
        for _ in range(n_new):
            logits = self(idx[:, -self.block_size:])[:, -1]
            if top_k is not None:
                kth = logits.topk(top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = torch.softmax(logits / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
