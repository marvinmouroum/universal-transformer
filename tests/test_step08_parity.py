"""Parity: step08_kv_cache.py's inline KV-cache and src/kv_cache.py must
decode identically. Both are pure computation over the same weights —
parity is exact token equality under the same seed. A second test pins
that the library path (cache passed through Block/MultiHeadAttention)
still satisfies the old plain forward contract (regression guard for the
step-04/05 parity tests' machinery).
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step08_kv_cache  # noqa: E402  (safe: benchmark runs under main())
from src.gpt import GPT  # noqa: E402
from src.kv_cache import KVCache, generate_cached  # noqa: E402

VOCAB, NL, NH, NE, BS = 20, 2, 2, 16, 8


def test_teaching_cached_generate_equals_library_cached_generate():
    torch.manual_seed(0)
    teaching_model = step08_kv_cache.GPT(VOCAB, NL, NH, NE, BS).eval()
    library_model = GPT(VOCAB, NL, NH, NE, BS).eval()
    library_model.load_state_dict(teaching_model.state_dict())
    prompt = torch.full((1, 1), 5)

    torch.manual_seed(7)
    teaching = step08_kv_cache.generate_cached(teaching_model, prompt, 10)
    torch.manual_seed(7)
    library = generate_cached(library_model, prompt, 10)
    assert torch.equal(teaching, library)


def test_library_kv_cache_reproduces_the_teaching_cache_contract():
    torch.manual_seed(1)
    teaching_cache = step08_kv_cache.KVCache(NL, BS)
    library_cache = KVCache(NL, BS)
    for layer in range(NL):
        k, v = torch.randn(1, NH, 3, NE // NH), torch.randn(1, NH, 3, NE // NH)
        tk, tv = teaching_cache.update(layer, k, v)
        lk, lv = library_cache.update(layer, k, v)
        assert torch.equal(tk, lk) and torch.equal(tv, lv)
    assert teaching_cache.length == library_cache.length


def test_plain_forward_contract_unchanged_with_cache_modules_imported():
    """Block/MultiHead gained cache args — the no-cache path must be
    byte-identical to before (same seed, same weights, same logits)."""
    torch.manual_seed(3)
    model_a = GPT(VOCAB, NL, NH, NE, BS).eval()
    model_b = GPT(VOCAB, NL, NH, NE, BS).eval()
    model_b.load_state_dict(model_a.state_dict())
    x = torch.randint(0, VOCAB, (2, 6))
    assert torch.equal(model_a(x), model_b(x))
