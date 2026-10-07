"""Parity: step06_gpt.py's inline GPT and src/gpt.py's canonical GPT must
compute the same thing. Identical submodule names let the state dict
transfer 1:1 — the test pins the naming contract, and replays generate()
under the same seed to pin the sampling knobs too.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step06_gpt  # noqa: E402  (safe: training runs under main())
from src.gpt import GPT as Canonical  # noqa: E402


def canonical_like(teaching):
    library = Canonical(
        vocab_size=30, n_layer=step06_gpt.N_LAYER, n_head=step06_gpt.N_HEAD,
        n_embd=step06_gpt.N_EMBD, block_size=step06_gpt.BLOCK_SIZE,
        dropout=step06_gpt.DROPOUT).eval()
    library.load_state_dict(teaching.state_dict())
    return library


def test_teaching_gpt_equals_library_gpt():
    torch.manual_seed(0)
    teaching = step06_gpt.GPT(vocab_size=30).eval()
    library = canonical_like(teaching)
    x = torch.randint(0, 30, (2, 12))
    assert torch.allclose(teaching(x), library(x), atol=1e-6)


def test_generate_matches_under_the_same_seed():
    torch.manual_seed(0)
    teaching = step06_gpt.GPT(vocab_size=30).eval()
    library = canonical_like(teaching)
    start = torch.full((1, 1), 2, dtype=torch.long)
    torch.manual_seed(42)
    a = teaching.generate(start, 24, temperature=0.8, top_k=10)
    torch.manual_seed(42)
    b = library.generate(start, 24, temperature=0.8, top_k=10)
    assert torch.equal(a, b)


def test_sinusoidal_positions_are_a_drop_in_replacement():
    """Flipping the flag swaps the PE table and removes its parameters —
    the model must still run and produce finite logits."""
    torch.manual_seed(1)
    learned = step06_gpt.GPT(vocab_size=25, sinusoidal=False).eval()
    sinus = step06_gpt.GPT(vocab_size=25, sinusoidal=True).eval()
    n_pos_learned = sum(p.numel() for p in learned.pos.parameters())
    n_pos_sinus = sum(p.numel() for p in sinus.pos.parameters())
    assert n_pos_learned == step06_gpt.BLOCK_SIZE * step06_gpt.N_EMBD
    assert n_pos_sinus == 0
    logits = sinus(torch.randint(0, 25, (2, 10)))
    assert logits.shape == (2, 10, 25)
    assert torch.isfinite(logits).all()
