"""Step 08 — KV-cache: why generation is O(n²) and how caching fixes it.

Every generate() so far re-ran the WHOLE stack over the WHOLE context:
producing token n costs a forward over n tokens, so n tokens cost
1+2+...+n ≈ n²/2 token-forwards — and almost all of that work is thrown
away, because the keys/values of past tokens never change. The fix
(engineering, not in either paper) is to keep them: PREFILL runs the
prompt once and every layer stores its K/V; each further step processes
ONE token, whose single query attends to all cached K/V. No causal mask
is needed on those steps — the cache ends in the present, there is no
future to mask. This file checks the two claims that matter: same seed
⇒ identical tokens as full recompute (while the window hasn't slid),
and a measured speedup that grows with context. We use an untrained
model: correctness and timing are weight-independent.
"""

import time

import torch
import torch.nn.functional as F

from src.gpt import GPT

device = "mps" if torch.backends.mps.is_available() else "cpu"

N_LAYER, N_HEAD, N_EMBD, BLOCK_SIZE = 4, 4, 128, 256


class KVCache:
    """Per-layer store of every past token's K/V: (B, h, T, d_head)."""

    def __init__(self, n_layer, block_size):
        self.block_size = block_size
        self.k = [None] * n_layer
        self.v = [None] * n_layer

    def update(self, layer, k, v):
        self.k[layer] = k if self.k[layer] is None else torch.cat(
            [self.k[layer], k], dim=2)
        self.v[layer] = v if self.v[layer] is None else torch.cat(
            [self.v[layer], v], dim=2)
        if self.k[layer].size(2) > self.block_size:  # window slid: evict
            self.k[layer] = self.k[layer][:, :, -self.block_size:]
            self.v[layer] = self.v[layer][:, :, -self.block_size:]
        return self.k[layer], self.v[layer]

    @property
    def length(self):
        return 0 if self.k[0] is None else self.k[0].size(2)


@torch.no_grad()
def generate_cached(model, idx, n_new):
    """Prefill once, then one token per step — O(n) instead of O(n²)."""
    bs = model.block_size
    cache = KVCache(len(model.blocks), bs)
    logits = model(idx[:, -bs:], cache=cache)[:, -1]      # prefill...
    for _ in range(n_new):              # ...and its logits are step one
        idx = torch.cat(
            [idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        pos = min(cache.length + 1, bs) - 1           # where the crop sits
        x = model.tok(idx[:, -1:]) + model.pos(
            torch.tensor([pos], device=idx.device))
        for i, block in enumerate(model.blocks):
            x = block(x, cache, i)   # ONE query attends to ALL cached K/V
        logits = model.head(model.ln_f(x))[:, -1]
    return idx


def equivalence(model, prompt, n_new=200):
    """Same seed -> identical tokens, while the window never slid."""
    torch.manual_seed(0)
    full = model.generate(prompt, n_new)
    torch.manual_seed(0)
    cached = generate_cached(model, prompt, n_new)
    assert torch.equal(full, cached), "cache changed the model's output!"
    print(f"equivalence: {n_new} sampled tokens identical to full recompute")


def benchmark(model, prompt, n_new=400):
    """Same horizon, both paths: wall-clock and token-forwards."""
    full_work = sum(min(i, BLOCK_SIZE) for i in range(1, n_new + 1))
    print(f"token-forwards for {n_new} tokens: "
          f"full recompute {full_work:,} vs cached {n_new:,}")
    for tag, fn in [("full recompute",
                     lambda: model.generate(prompt, n_new)),
                    ("kv-cached      ",
                     lambda: generate_cached(model, prompt, n_new))]:
        fn()                                          # MPS warm-up
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        print(f"{tag}: {n_new} tokens in {dt:5.2f}s  ->  {n_new / dt:5.0f} tok/s")


def main():
    for device in ("mps", "cpu") if torch.backends.mps.is_available() else ("cpu",):
        torch.manual_seed(1337)
        model = GPT(65, N_LAYER, N_HEAD, N_EMBD,
                    BLOCK_SIZE).to(device).eval()
        prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
        print(f"--- {device} ---")
        if device == "mps":
            equivalence(model, prompt)
        benchmark(model, prompt)


if __name__ == "__main__":
    main()
