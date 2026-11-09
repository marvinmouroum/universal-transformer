"""Canonical encoder–decoder Transformer (Vaswani 2017, §3.1, §3.2.3).

The second classic type: an encoder READS a source sequence, a decoder
WRITES a target, joined by cross-attention — queries come from the
decoder stream, keys/values from the encoder output (the "memory").
Self-attention can only ever mix positions of ONE sequence with itself;
the cross sublayer is the bridge between two. The encoder attends
BIDIRECTIONALLY (a source is fully given — nothing to hide), the
decoder stays causal (§3.2.3's masked self-attention).

Padding is an explicit part of the API, not a silent convention:
variable-length batches are padded to the longest row and
`padding_mask(lengths, ...)` yields the bool (True = forbidden key)
every attention needs — encoder self-attention, decoder self-attention
(combined with the causal mask) and cross-attention — while the loss
excludes pads via `ignore_index`.

Deviations from the paper, documented in PAPER_REVIEW.md: pre-LN instead
of 2017 post-LN (repo-wide choice), one shared token table for both
stacks (§3.4 suggests sharing), plain AdamW instead of Eq. 6 warmup, and
greedy argmax decoding instead of the paper's beam search — teaching
scale, not production decoding.
"""

import torch
import torch.nn as nn

from src.attention import causal_mask, scaled_dot_product_attention
from src.block import Block
from src.multihead import MultiHeadAttention
from src.positional import LearnedPositionalEmbedding


def padding_mask(lengths, max_len):
    """True where a row is PADDING (beyond its true length): (B, max_len).

    The explicit API for variable-length batches. Unsqueezed to
    `(B, 1, 1, S)` it broadcasts over heads and query positions against
    4-D scores `(B, h, T, S)`. Assumes every length >= 1 — a fully
    padded row would leave softmax without a single allowed key.
    """
    return torch.arange(max_len, device=lengths.device)[None] >= lengths[:, None]


class CrossAttention(nn.Module):
    """Multi-head attention across two sequences (§3.2.3): Q from the
    decoder stream `x`, K/V from the encoder output `memory`. No causal
    mask — every decoder position may read the whole, already-complete
    source; only the source's padding mask applies."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must split evenly into heads"
        self.n_head, self.d_head = n_head, n_embd // n_head
        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.kv = nn.Linear(n_embd, 2 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)  # W^O mixes the heads

    def forward(self, x, memory, mask=None):
        B, T, C = x.shape
        h, d = self.n_head, self.d_head
        q = self.q(x).view(B, T, h, d).transpose(1, 2)
        kv = self.kv(memory).view(B, -1, 2 * h, d).transpose(1, 2)
        k, v = kv.chunk(2, dim=1)
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class DecoderLayer(nn.Module):
    """§3.1 decoder layer, THREE residual sublayers: masked self-attn,
    cross-attn to the memory, position-wise MLP (pre-LN, like Block)."""

    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.self_attn = MultiHeadAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.cross = CrossAttention(n_embd, n_head)
        self.ln3 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(  # same shape as Block's MLP (§3.3)
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x, memory, self_mask=None, cross_mask=None):
        x = x + self.self_attn(self.ln1(x), mask=self_mask)
        x = x + self.cross(self.ln2(x), memory, cross_mask)
        return x + self.mlp(self.ln3(x))


class EncoderDecoder(nn.Module):
    """tok + pos -> bidirectional encoder blocks -> decoder layers
    (causal self-attn + cross-attn) -> vocab logits. One shared token
    table for both stacks (§3.4); the output head stays separate."""

    def __init__(self, vocab_size, n_layer, n_head, n_embd, block_size,
                 pad_id, bos_id, eos_id, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = LearnedPositionalEmbedding(block_size, n_embd)
        self.encoder = nn.ModuleList(
            Block(n_embd, n_head, dropout) for _ in range(n_layer))
        self.decoder = nn.ModuleList(
            DecoderLayer(n_embd, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def encode(self, src, lengths):
        """Source -> (memory, src_pad). Bidirectional: padding is the
        encoder's ONLY mask — there is no future in a complete source."""
        src_pad = padding_mask(lengths, src.size(1))[:, None, None, :]
        x = self.tok(src) + self.pos(torch.arange(src.size(1),
                                                  device=src.device))
        for block in self.encoder:
            x = block(x, mask=src_pad)
        return x, src_pad

    def _decode(self, tgt_in, memory, src_pad):
        """Decoder stack, teacher-forced over a (partial) target: the
        self-attention mask is causal AND target-padding; cross-attention
        sees every source position except its padding."""
        T = tgt_in.size(1)
        x = self.tok(tgt_in) + self.pos(torch.arange(T, device=tgt_in.device))
        future = causal_mask(T, tgt_in.device)[None, None]     # (1, 1, T, T)
        padded = (tgt_in == self.pad_id)[:, None, None, :]     # dead keys
        for layer in self.decoder:
            x = layer(x, memory, future | padded, src_pad)
        return self.head(self.ln_f(x))

    def forward(self, src, lengths, tgt_in):
        """Teacher-forced logits over `tgt_in` — the training path."""
        memory, src_pad = self.encode(src, lengths)
        return self._decode(tgt_in, memory, src_pad)

    @torch.no_grad()
    def greedy_decode(self, src, lengths, max_len):
        """Batched argmax decoding: start at BOS, run exactly max_len
        steps; after EOS a row only emits pad (frozen), so the output
        width is deterministic. Each step re-runs the decoder stack —
        step 08's KV-cache is the fix for that."""
        memory, src_pad = self.encode(src, lengths)
        ys = torch.full((src.size(0), 1), self.bos_id, dtype=torch.long,
                        device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self._decode(ys, memory, src_pad)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            done |= nxt == self.eos_id
        return ys
