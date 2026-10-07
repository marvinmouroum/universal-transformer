"""Parity: the teaching file's inline Block and src/block.py must compute
the same thing. Both are pre-LN blocks; identical submodule names let the
state dict transfer 1:1 — the test proves the naming contract holds.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step05_block  # noqa: E402  (safe: training runs under main())
from src.block import Block as Canonical  # noqa: E402


def test_teaching_block_equals_library_block():
    torch.manual_seed(0)
    teaching = step05_block.Block(step05_block.N_EMBD, step05_block.N_HEAD)
    library = Canonical(step05_block.N_EMBD, step05_block.N_HEAD,
                        dropout=step05_block.DROPOUT)
    library.load_state_dict(teaching.state_dict())
    library.eval()
    teaching.eval()

    x = torch.randn(3, 9, step05_block.N_EMBD)
    assert torch.allclose(teaching(x), library(x), atol=1e-6)


def test_two_blocks_stack_into_the_teaching_lm():
    """The canonical block can replace the inline one inside the LM."""
    torch.manual_seed(1)
    lm = step05_block.BlockLM(vocab_size=20, n_layer=2)
    canonical = Canonical(step05_block.N_EMBD, step05_block.N_HEAD,
                          dropout=step05_block.DROPOUT)
    canonical.load_state_dict(lm.blocks[0].state_dict())
    lm.blocks[0] = canonical
    logits = lm(torch.randint(0, 20, (2, 5)))
    assert logits.shape == (2, 5, 20)
    assert torch.isfinite(logits).all()


def test_stacking_changes_the_function():
    """Depth must matter: applying the block twice is NOT applying once —
    the second block reads the first's output and refines it."""
    torch.manual_seed(2)
    block = Canonical(16, 2)
    x = torch.randn(1, 6, 16)
    assert not torch.allclose(block(x), block(block(x)), atol=1e-5)
