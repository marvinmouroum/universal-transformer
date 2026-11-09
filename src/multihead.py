"""Canonical multi-head causal self-attention (Vaswani 2017, §3.2.2).

    MultiHead(Q, K, V) = Concat(head_1, …, head_h) W^O            (Eq. 2)
    head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)                 (Eqs. 3–4)

Implementation note: the teaching file (step04_multihead.py) uses h separate
`Head` modules, which reads like the equations. Here all h heads are computed
with ONE batched projection and a reshape — mathematically identical, pinned
by tests/test_step04_parity.py. Scores are scaled by 1/sqrt(d_head), the
per-head width, exactly as Eq. 1 requires (not by the model width).

Since step 08, forward optionally takes a KV cache: k/v of the incoming
tokens are appended to the cache before attention, so incremental decoding
attends to every past token without recomputing it (see src/kv_cache.py).

Since step 09, forward also accepts an explicit `mask` override (bool,
True = forbidden, broadcastable against the (B, h, T, S) scores): the
encoder passes a padding-only mask — bidirectional, no causal triangle —
and cross-attention passes source padding. Default None keeps the causal
contract above byte-identical.
"""

import torch
import torch.nn as nn

from src.attention import causal_mask, scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """h causal heads in parallel subspaces + output projection W^O."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must split evenly into heads"
        self.n_head, self.d_head = n_head, n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)  # W^O

    def split_heads(self, t):
        """(B, T, C) -> (B, h, T, d_head): one batch dim per head."""
        B, T, _ = t.shape
        return t.view(B, T, self.n_head, self.d_head).transpose(1, 2)

    def forward(self, x, cache=None, layer_idx=0, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = map(self.split_heads, (q, k, v))
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)
        # default mask as before: causal on full passes, none on cached
        # single-token steps. The explicit override (step 09) replaces it
        # wholesale — padding-only masks make attention bidirectional.
        if mask is None and k.size(2) == T:
            mask = causal_mask(k.size(2), x.device)
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # concat heads
        return self.proj(out)
