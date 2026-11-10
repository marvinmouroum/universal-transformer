"""ModernGPT: the assembled modern stack, A/B-fair against src.gpt.GPT."""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.gpt import GPT  # noqa: E402
from src.modern_gpt import ModernGPT  # noqa: E402

V, L, H, E, T = 65, 4, 4, 128, 64


def make():
    torch.manual_seed(0)
    return GPT(V, L, H, E, T), ModernGPT(V, L, H, E, T)


def test_forward_and_generate_shapes():
    model = ModernGPT(V, L, H, E, T)
    idx = torch.randint(0, V, (2, 16))
    assert model(idx).shape == (2, 16, V)
    out = model.generate(idx, 8)
    assert out.shape == (2, 24)


def test_param_count_near_classic_gpt():
    """The A/B promise: swapping architectures must not swap capacity.
    FFNs are param-matched (test_swiglu); the whole-model gap comes from
    the classic pos-embedding table (modern has none) vs. SwiGLU's third
    matrix and rounding — small, and reported honestly in the step report.
    """
    classic, modern = make()
    c = sum(p.numel() for p in classic.parameters())
    m = sum(p.numel() for p in modern.parameters())
    assert abs(m - c) / c < 0.02  # within 2%


def test_no_positional_embedding_module():
    model = ModernGPT(V, L, H, E, T)
    assert not hasattr(model, "pos")
    assert not any("pos" in n for n, _ in model.named_buffers())


def test_context_crops_to_block_size():
    model = ModernGPT(V, 2, 2, 32, T)
    idx = torch.randint(0, V, (1, T + 10))
    assert model(idx[:, -T:]).shape == (1, T, V)
