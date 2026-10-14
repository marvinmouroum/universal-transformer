"""Canonical KV-cache: incremental decoding (engineering, not in either
paper under review).

Full-recompute generation is O(n²): producing token n re-runs the whole
stack over all n tokens, discarding every K/V it just computed. The cache
keeps them. Prefill runs the prompt once (normal causal attention, but
each layer leaves its K/V behind); every following step processes ONE
token — its query attends to all cached K/V, where causality is already
guaranteed by construction (the cache ends in the present, so there is no
future to mask).

Position bookkeeping: the newest token always sits at window position
min(len, block_size) - 1, exactly where full-recompute's crop would put
it. Past block_size the cache evicts its oldest row (the token fell out
of the window), while surviving tokens KEEP their original positional
embedding — full recompute instead renumbers the window 0..255. The two
modes are therefore provably identical until the window starts sliding
and legitimately diverge after; the parity test pins the identical part.
"""

import torch
import torch.nn.functional as F

from src.attention import causal_mask


class KVCache:
    """Per-layer rolling store: K and V of every token so far, each
    (B, h, T, d_head). update() appends and returns the full K/V."""

    def __init__(self, n_layer, block_size):
        self.block_size = block_size
        self.k = [None] * n_layer
        self.v = [None] * n_layer

    def update(self, layer, k, v):
        self.k[layer] = k if self.k[layer] is None else torch.cat(
            [self.k[layer], k], dim=2)
        self.v[layer] = v if self.v[layer] is None else torch.cat(
            [self.v[layer], v], dim=2)
        if self.k[layer].size(2) > self.block_size:  # window slides: evict
            self.k[layer] = self.k[layer][:, :, -self.block_size:]
            self.v[layer] = self.v[layer][:, :, -self.block_size:]
        return self.k[layer], self.v[layer]

    @property
    def length(self):
        return 0 if self.k[0] is None else self.k[0].size(2)


def _sample(logits, temperature, top_k):
    """The sampling tail of GPT.generate: top-k mask, sharpen, draw."""
    if top_k is not None:
        kth = logits.topk(top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, 1)


@torch.no_grad()
def generate_cached(model, idx, n_new, temperature=1.0, top_k=None):
    """Same contract as GPT.generate, O(n) instead of O(n²)."""
    cache = KVCache(len(model.blocks), model.block_size)
    window = idx[:, -model.block_size:]
    logits = model(window, cache=cache)[:, -1]      # prefill: one full pass
    for _ in range(n_new):                          # its logits are step 1
        idx = torch.cat(
            [idx, _sample(logits, temperature, top_k)], dim=1)
        pos = min(cache.length + 1, model.block_size) - 1
        x = model.tok(idx[:, -1:]) + model.pos(
            torch.tensor([pos], device=idx.device))
        for i, block in enumerate(model.blocks):
            x = block(x, cache, i)                  # q over all cached K/V
        logits = model.head(model.ln_f(x))[:, -1]
    return idx
