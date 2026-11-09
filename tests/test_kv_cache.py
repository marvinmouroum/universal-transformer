"""Property tests for src/kv_cache.py — incremental decoding."""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.gpt import GPT  # noqa: E402
from src.kv_cache import KVCache, generate_cached  # noqa: E402

VOCAB, NL, NH, NE, BS = 20, 2, 2, 16, 8


def make():
    torch.manual_seed(8)
    return GPT(VOCAB, NL, NH, NE, BS).eval()


def test_cache_appends_and_returns_full_kv():
    cache = KVCache(n_layer=1, block_size=8)
    k1 = torch.randn(1, 2, 3, 4)
    out_k, out_v = cache.update(0, k1, torch.randn(1, 2, 3, 4))
    assert out_k.shape == (1, 2, 3, 4) and cache.length == 3
    out_k, _ = cache.update(0, torch.randn(1, 2, 2, 4),
                            torch.randn(1, 2, 2, 4))
    assert cache.length == 5
    assert torch.equal(out_k[:, :, :3], k1)  # old entries untouched


def test_cache_evicts_oldest_when_window_slides():
    cache = KVCache(n_layer=1, block_size=4)
    first = torch.randn(1, 2, 4, 4)
    cache.update(0, first, torch.randn(1, 2, 4, 4))
    cache.update(0, torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
    assert cache.length == 4  # capped, never grows past block_size
    assert not torch.equal(cache.k[0][:, :, :4], first)  # oldest row gone


def test_cached_step_equals_full_forward():
    """THE core property: one cached step reproduces the full forward's
    next-token logits exactly (no sliding involved)."""
    model = make()
    prompt = torch.randint(0, VOCAB, (1, 5))
    cache = KVCache(NL, BS)
    model(prompt, cache=cache)
    nxt = torch.randint(0, VOCAB, (1, 1))
    pos = min(cache.length + 1, BS) - 1
    x = model.tok(nxt) + model.pos(torch.tensor([pos]))
    for i, block in enumerate(model.blocks):
        x = block(x, cache, i)
    with torch.no_grad():
        cached_logits = model.head(model.ln_f(x))[:, -1]
        full_logits = model(torch.cat([prompt, nxt], dim=1))[:, -1]
    assert torch.allclose(cached_logits, full_logits, atol=1e-5)


def test_cached_generation_matches_full_within_the_window():
    model = make()
    prompt = torch.full((1, 1), 3)
    torch.manual_seed(42)
    full = model.generate(prompt, BS - 1)  # cache never evicts in here
    torch.manual_seed(42)
    cached = generate_cached(model, prompt, BS - 1)
    assert torch.equal(full, cached)


def test_cached_generation_handles_prompts_and_sliding():
    """Long prompt (cropped prefill) + generation past block_size must
    run — outputs may diverge from full recompute, shapes may not."""
    model = make()
    prompt = torch.randint(0, VOCAB, (1, BS + 4))
    out = generate_cached(model, prompt, 6)
    assert out.shape == (1, BS + 10)
    assert torch.equal(out[:, :BS + 4], prompt)


def test_all_layers_are_cached_independently():
    model = make()
    cache = KVCache(NL, BS)
    model(torch.randint(0, VOCAB, (1, 6)), cache=cache)
    assert cache.length == 6
    assert len(cache.k) == NL and all(t is not None for t in cache.k)
    assert not torch.allclose(cache.k[0], cache.k[1])  # per-layer, not shared
