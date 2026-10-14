"""Property tests for src/gpt.py — the assembled decoder (§3.1)."""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.gpt import GPT  # noqa: E402

VOCAB, NL, NH, NE, BS = 20, 2, 2, 16, 8


def make(**kw):
    cfg = dict(vocab_size=VOCAB, n_layer=NL, n_head=NH, n_embd=NE,
               block_size=BS)
    cfg.update(kw)
    torch.manual_seed(6)
    return GPT(**cfg).eval()


def test_forward_scores_every_position():
    logits = make()(torch.randint(0, VOCAB, (3, 6)))
    assert logits.shape == (3, 6, VOCAB)
    assert torch.isfinite(logits).all()


def test_generate_crops_long_prompts_to_block_size():
    """The PE table caps forward() at block_size tokens, so generate()
    must crop: given the same seed, sampling from a long prompt and from
    its last block_size tokens must be identical — the crop is lossless
    for generation."""
    m = make()
    prompt = torch.randint(0, VOCAB, (1, BS + 5))
    torch.manual_seed(3)
    a = m.generate(prompt, 2)
    torch.manual_seed(3)
    b = m.generate(prompt[:, -BS:], 2)
    assert a.shape == (1, BS + 7)
    assert torch.equal(a[:, BS + 5:], b[:, BS:])  # same sampled tokens
    assert torch.equal(a[:, :BS + 5], prompt)  # prompt kept intact


def test_top_k_one_is_greedy_argmax():
    """top_k=1 -inf's everything but the best logit -> deterministic."""
    m = make()
    start = torch.full((2, 1), 3)
    with torch.no_grad():
        first = m(start)[:, -1].argmax(-1)
    out = m.generate(start, 5, top_k=1)
    assert out.shape == (2, 6)
    assert torch.equal(out[:, 1], first)
    torch.manual_seed(0)
    assert torch.equal(out, m.generate(start, 5, top_k=1))


def test_top_k_restricts_sampling_to_the_k_best():
    m = make()
    start = torch.full((1, 1), 3)
    with torch.no_grad():
        allowed = set(m(start)[0, -1].topk(5).indices.tolist())
    for seed in range(8):
        torch.manual_seed(seed)
        token = m.generate(start, 1, top_k=5)[0, 1].item()
        assert token in allowed


def test_full_vocab_top_k_equals_no_top_k():
    """Neutral values: temperature 1.0 and k = vocab must be a no-op."""
    m = make()
    start = torch.full((1, 1), 3)
    torch.manual_seed(7)
    plain = m.generate(start, 10)
    torch.manual_seed(7)
    k_all = m.generate(start, 10, temperature=1.0, top_k=VOCAB)
    assert torch.equal(plain, k_all)


def test_temperature_sharpens_or_flattens_the_softmax():
    """T < 1 must sharpen (higher max prob), T > 1 flatten toward uniform."""
    m = make()
    x = torch.randint(0, VOCAB, (1, 4))
    with torch.no_grad():
        logits = m(x)[:, -1]
    sharp = torch.softmax(logits / 0.5, -1)
    flat = torch.softmax(logits / 2.0, -1)
    assert sharp.max() > flat.max()
    assert sharp.max() > 2 * flat.max()  # sharpening dominates noticeably


def test_generation_is_seeded_and_repeatable():
    m = make()
    start = torch.full((1, 1), 3)
    torch.manual_seed(11)
    a = m.generate(start, 12, temperature=0.9, top_k=6)
    torch.manual_seed(11)
    b = m.generate(start, 12, temperature=0.9, top_k=6)
    assert torch.equal(a, b)
    assert a.shape == (1, 13)
