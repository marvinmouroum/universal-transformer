"""Parity: step10_modern.py's inline modern stack and the canonical
src/modern_gpt.py must compute the same thing. Identical submodule names
let the state dict transfer 1:1 — logits are pinned identical under the
same weights, so the teaching copy and the library cannot drift apart.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step10_modern  # noqa: E402  (safe: training runs under main())
from src.modern_gpt import ModernGPT as Library  # noqa: E402


def test_inline_stack_equals_library_stack():
    torch.manual_seed(0)
    teaching = step10_modern.ModernGPT(vocab_size=65).eval()
    library = Library(65, step10_modern.N_LAYER, step10_modern.N_HEAD,
                      step10_modern.N_EMBD,
                      step10_modern.BLOCK_SIZE).eval()
    library.load_state_dict(teaching.state_dict())
    idx = torch.randint(0, 65, (3, 32))
    with torch.no_grad():
        assert torch.allclose(teaching(idx), library(idx), atol=1e-5)


def test_generate_matches():
    torch.manual_seed(1)
    teaching = step10_modern.ModernGPT(vocab_size=65).eval()
    library = Library(65, step10_modern.N_LAYER, step10_modern.N_HEAD,
                      step10_modern.N_EMBD,
                      step10_modern.BLOCK_SIZE).eval()
    library.load_state_dict(teaching.state_dict())
    torch.manual_seed(42)
    a = teaching.generate(torch.zeros(1, 4, dtype=torch.long), 10,
                          temperature=0.8, top_k=20)
    torch.manual_seed(42)
    b = library.generate(torch.zeros(1, 4, dtype=torch.long), 10,
                         temperature=0.8, top_k=20)
    assert torch.equal(a, b)
