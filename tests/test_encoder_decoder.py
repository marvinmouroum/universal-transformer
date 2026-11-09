"""Property tests for src/encoder_decoder.py — the bridge and the masks.

Pins what cross-attention and padding are FOR: the encoder must be
bidirectional, the decoder causal, and padded positions dead keys in
every attention — verified by tampering with them and observing nothing.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.encoder_decoder import (  # noqa: E402
    CrossAttention,
    EncoderDecoder,
    padding_mask,
)

PAD, BOS, EOS = 12, 10, 11
VOCAB, NL, NH, NE, BS = 13, 2, 2, 32, 16


def make():
    torch.manual_seed(9)
    return EncoderDecoder(VOCAB, NL, NH, NE, BS, pad_id=PAD, bos_id=BOS,
                          eos_id=EOS).eval()


def test_padding_mask_true_exactly_beyond_each_length():
    pad = padding_mask(torch.tensor([3, 1, 5]), 6)
    assert pad.dtype == torch.bool and pad.shape == (3, 6)
    assert pad[0].tolist() == [False] * 3 + [True] * 3
    assert pad[1].tolist() == [False] + [True] * 5
    assert pad[2].tolist() == [False] * 5 + [True]


def test_cross_attention_shape_across_different_lengths():
    torch.manual_seed(5)
    cross = CrossAttention(NE, NH).eval()
    out = cross(torch.randn(2, 4, NE), torch.randn(2, 6, NE))
    assert out.shape == (2, 4, NE)  # queries follow x, keys follow memory


def test_cross_attention_mask_makes_padded_memory_invisible():
    """With the padding mask, tampering with memory AT pad positions
    cannot change the output; without the mask it does — so the mask,
    not luck, guards the bridge."""
    torch.manual_seed(5)
    cross = CrossAttention(NE, NH).eval()
    x = torch.randn(2, 4, NE)
    memory = torch.randn(2, 6, NE)
    pad = padding_mask(torch.tensor([4, 2]), 6)[:, None, None, :]
    out_masked = cross(x, memory, mask=pad)
    tampered = memory.clone()
    tampered[0, 4:] += 100.0
    tampered[1, 2:] += 100.0
    assert torch.allclose(cross(x, tampered, mask=pad), out_masked, atol=1e-5)
    assert not torch.allclose(cross(x, tampered), out_masked, atol=1e-5)


def test_encoder_is_bidirectional_all_positions_see_the_swap():
    """Swap two SOURCE tokens: a causal stack would leave every position
    before the swap untouched — here EVERY memory row must change."""
    model = make()
    src = torch.tensor([[3, 4, 5, 6, 7, 8]])
    lengths = torch.tensor([6])
    swapped = src.clone()
    swapped[0, 1], swapped[0, 4] = src[0, 4], src[0, 1]
    mem_a, _ = model.encode(src, lengths)
    mem_b, _ = model.encode(swapped, lengths)
    for pos in range(6):
        assert not torch.allclose(mem_a[0, pos], mem_b[0, pos], atol=1e-5)


def test_decoder_position_i_cannot_see_future_j():
    """Perturbing ONE later decoder input leaves earlier logits untouched
    (the causal contract survives the cross-attention bridge) and the
    other batch row completely unchanged."""
    model = make()
    src = torch.randint(3, 10, (2, 5))
    lengths = torch.tensor([5, 3])
    tgt = torch.randint(3, 10, (2, 6))
    base = model(src, lengths, tgt)
    pert = tgt.clone()
    pert[0, 4] = (pert[0, 4] + 1) % 10
    changed = model(src, lengths, pert)
    assert torch.allclose(base[0, :4], changed[0, :4], atol=1e-5)
    assert not torch.allclose(base[0, 4], changed[0, 4], atol=1e-5)
    assert torch.equal(base[1], changed[1])


def test_target_padding_is_dead_keys_in_decoder_self_attention():
    """Real queries must score identically whether the pad tail holds
    PAD or junk ids — target padding must not leak into the context."""
    model = make()
    src = torch.randint(3, 10, (1, 4))
    lengths = torch.tensor([4])
    tgt_pad = torch.tensor([[BOS, 5, 6, EOS, PAD, PAD]])
    tgt_junk = torch.tensor([[BOS, 5, 6, EOS, 7, 8]])
    assert torch.allclose(model(src, lengths, tgt_pad)[:, :4],
                          model(src, lengths, tgt_junk)[:, :4], atol=1e-5)


def test_greedy_decode_starts_at_bos_and_freezes_finished_rows():
    """Head rigged to always predict EOS: every row emits EOS once and
    then freezes to pad — BOS start, stop marker, deterministic width."""
    model = make()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.fill_(-10.0)
        model.head.bias[EOS] = 10.0
        model.head.bias[PAD] = -20.0
    src = torch.randint(3, 10, (2, 4))
    out = model.greedy_decode(src, torch.tensor([4, 2]), 6)
    assert out.shape == (2, 7)  # BOS + exactly max_len steps
    assert (out[:, 0] == BOS).all()
    assert (out[:, 1] == EOS).all()
    assert (out[:, 2:] == PAD).all()  # frozen: pad after the stop marker
