"""Step 09 — Encoder–decoder: attention across TWO sequences.

GPT (step 06) is one sequence talking to itself. The 2017 paper's real
target was seq2seq: an encoder READS the source, a decoder WRITES the
target, joined by CROSS-ATTENTION (§3.2.3): queries come from the
decoder stream, keys/values from the encoder output (the "memory").
That is what self-attention cannot do — it only ever mixes positions of
ONE sequence with itself; the cross sublayer bridges two. The encoder
is BIDIRECTIONAL (a source is fully given, nothing to hide) while the
decoder stays causal. Variable-length rows are padded to the batch max,
so a padding mask (True = forbidden key) must guard every attention and
ignore_index the loss — else real tokens average in garbage. Proof of
the shape: sort random digit rows, learned from examples alone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attention import causal_mask, scaled_dot_product_attention
from src.block import Block
from src.multihead import MultiHeadAttention
from src.positional import LearnedPositionalEmbedding

device = "mps" if torch.backends.mps.is_available() else "cpu"

# Justified exception per WORKFLOW.md: bridge AND masks are both this
# step's concept, so it runs slightly over 100 substantive lines.
N_LAYER, N_HEAD, N_EMBD, BLOCK_SIZE = 2, 2, 64, 16
MAX_SRC, STEPS, BATCH, N_TRAIN = 8, 2000, 64, 4608
PAD, BOS, EOS, VOCAB = 12, 10, 11, 13  # specials LAST: sort parks 12s at tail


def padding_mask(lengths, max_len):
    """True where a row is padding: (B, max_len) — the explicit API for
    variable-length batches; both attention masks below derive from it."""
    return torch.arange(max_len, device=lengths.device)[None] >= lengths[:, None]


class CrossAttention(nn.Module):
    """Eqs. 2-4 across two sequences: Q from the decoder stream, K/V from
    the encoder output. No causal mask — every decoder position may read
    the whole, already-complete source."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head, self.d_head = n_head, n_embd // n_head
        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.kv = nn.Linear(n_embd, 2 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)  # W^O mixes the heads

    def forward(self, x, memory, mask=None):
        B, T, C = x.shape
        h, d = self.n_head, self.d_head
        q = self.q(x).view(B, T, h, d).transpose(1, 2)
        k, v = self.kv(memory).view(B, -1, 2 * h, d).transpose(1, 2).chunk(2, 1)
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class DecoderLayer(nn.Module):
    """§3.1's three decoder sublayers: causal self-attn, cross-attn to
    the memory, position-wise MLP — each its own residual stream (pre-LN)."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.self_attn = MultiHeadAttention(n_embd, n_head)  # causal default
        self.ln2 = nn.LayerNorm(n_embd)
        self.cross = CrossAttention(n_embd, n_head)
        self.ln3 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                 nn.Dropout(0.0),  # recipe slot; no-op here
                                 nn.Linear(4 * n_embd, n_embd))

    def forward(self, x, memory, self_mask, cross_mask):
        x = x + self.self_attn(self.ln1(x), mask=self_mask)
        x = x + self.cross(self.ln2(x), memory, cross_mask)
        return x + self.mlp(self.ln3(x))


class Seq2Seq(nn.Module):
    """tok + pos -> bidirectional encoder blocks -> decoder layers -> logits.
    One shared token table (§3.4); the output head stays separate."""

    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, N_EMBD)
        self.pos = LearnedPositionalEmbedding(BLOCK_SIZE, N_EMBD)
        self.encoder = nn.ModuleList(  # Block, but the ONLY mask is padding:
            Block(N_EMBD, N_HEAD) for _ in range(N_LAYER))  # bidirectional
        self.decoder = nn.ModuleList(
            DecoderLayer(N_EMBD, N_HEAD) for _ in range(N_LAYER))
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, VOCAB)

    def encode(self, src, lengths):
        """Source -> memory; padding is the encoder's ONLY mask."""
        pad = padding_mask(lengths, src.size(1))[:, None, None, :]
        x = self.tok(src) + self.pos(torch.arange(src.size(1), device=src.device))
        for block in self.encoder:
            x = block(x, mask=pad)
        return x, pad

    def _decode(self, tgt_in, memory, pad):
        """Decoder stack, teacher-forced: self-attn masked causal | padding."""
        T = tgt_in.size(1)
        x = self.tok(tgt_in) + self.pos(torch.arange(T, device=tgt_in.device))
        self_mask = causal_mask(T, tgt_in.device)[None, None] | (tgt_in == PAD)[:, None, None, :]
        for layer in self.decoder:
            x = layer(x, memory, self_mask, pad)
        return self.head(self.ln_f(x))

    def forward(self, src, lengths, tgt_in):
        memory, pad = self.encode(src, lengths)
        return self._decode(tgt_in, memory, pad)

    @torch.no_grad()
    def greedy_decode(self, src, lengths, max_len):
        """Argmax from BOS, exactly max_len steps; after EOS a row only
        emits pad (frozen), so the output width is deterministic."""
        memory, pad = self.encode(src, lengths)
        ys = torch.full((src.size(0), 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self._decode(ys, memory, pad)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            done |= nxt == EOS
        return ys


def make_examples(n):
    """Random digit rows (length 1..MAX_SRC) + sorted targets: input
    [BOS s1..sL], output [s1..sL EOS], both padded to fixed width."""
    lengths = torch.randint(1, MAX_SRC + 1, (n,))
    digits = torch.randint(0, 10, (n, MAX_SRC))
    real = lengths[:, None] > torch.arange(MAX_SRC)[None, :]
    body = torch.where(real, digits, torch.full_like(digits, PAD)).sort(1).values
    src = torch.where(real, digits, torch.full_like(digits, PAD))
    tout = F.pad(body, (0, 1), value=PAD)
    tout[torch.arange(n), lengths] = EOS  # first slot after the digits
    tin = F.pad(body, (1, 0), value=BOS)  # [BOS, s1..sL, PAD...]
    return lengths, src, tin, tout


def main():
    torch.manual_seed(1337)
    tr_l, tr_s, tr_in, tr_out = [t.to(device) for t in make_examples(N_TRAIN)]
    va_l, va_s, _, va_out = [t.to(device) for t in make_examples(512)]
    model = Seq2Seq().to(device)
    print(f"enc-dec seq2seq: sort <= {MAX_SRC} digits | {N_LAYER}+{N_LAYER} "
          f"layers x {N_HEAD} heads x {N_EMBD} | device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(STEPS):
        i = torch.randint(0, N_TRAIN, (BATCH,), device=device)
        logits = model(tr_s[i], tr_l[i], tr_in[i])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), tr_out[i].reshape(-1),
                               ignore_index=PAD)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == STEPS - 1:
            print(f"step {step:4d} | train loss {loss.item():.3f}")

    model.eval()
    pred = model.greedy_decode(va_s, va_l, MAX_SRC + 1)[:, 1:]  # drop BOS
    match = pred == va_out  # digits + EOS + pad tail, aligned
    ok = (match & (va_out != PAD)).sum().item()
    n_tok = int((va_out != PAD).sum())
    print(f"val seq acc {match.all(dim=1).float().mean().item():.1%} | "
          f"val token acc {ok / n_tok:.1%} | "
          f"params {sum(p.numel() for p in model.parameters()):,}")
    for r in range(3):
        L = int(va_l[r])
        print(f"  src {va_s[r, :L].tolist()} -> gold {va_out[r, :L + 1].tolist()}"
              f" | pred {pred[r, :L + 1].tolist()}")


if __name__ == "__main__":
    main()
