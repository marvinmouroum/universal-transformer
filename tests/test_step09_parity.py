"""Parity: step09_encoder_decoder.py's inline seq2seq and the canonical
src/encoder_decoder.py must compute the same thing. Identical submodule
names let the state dict transfer 1:1 — teacher-forced logits and the
greedy decode loop are pinned identical under the same weights, so the
teaching copy and the library cannot drift apart silently.
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step09_encoder_decoder  # noqa: E402  (safe: training runs under main())
from src.encoder_decoder import EncoderDecoder, padding_mask  # noqa: E402


def library_like(teaching):
    library = EncoderDecoder(
        vocab_size=step09_encoder_decoder.VOCAB,
        n_layer=step09_encoder_decoder.N_LAYER,
        n_head=step09_encoder_decoder.N_HEAD,
        n_embd=step09_encoder_decoder.N_EMBD,
        block_size=step09_encoder_decoder.BLOCK_SIZE,
        pad_id=step09_encoder_decoder.PAD,
        bos_id=step09_encoder_decoder.BOS,
        eos_id=step09_encoder_decoder.EOS).eval()
    library.load_state_dict(teaching.state_dict())
    return library


def small_batch():
    lengths, src, tin, _ = step09_encoder_decoder.make_examples(4)
    return lengths, src, tin


def test_teaching_seq2seq_equals_library_encoder_decoder():
    torch.manual_seed(0)
    teaching = step09_encoder_decoder.Seq2Seq().eval()
    library = library_like(teaching)
    lengths, src, tin = small_batch()
    assert torch.allclose(teaching(src, lengths, tin),
                          library(src, lengths, tin), atol=1e-6)


def test_greedy_decode_matches_under_the_same_weights():
    torch.manual_seed(0)
    teaching = step09_encoder_decoder.Seq2Seq().eval()
    library = library_like(teaching)
    lengths, src, tin = small_batch()
    assert torch.equal(teaching.greedy_decode(src, lengths, 10),
                       library.greedy_decode(src, lengths, 10))


def test_padding_mask_contract_is_shared():
    """The teaching helper and the canonical one produce the same bools."""
    lengths = torch.tensor([3, 1, 6])
    assert torch.equal(step09_encoder_decoder.padding_mask(lengths, 8),
                       padding_mask(lengths, 8))
