"""Step 10 — Modern architecture variants: RoPE, RMSNorm, SwiGLU.

Everything so far is the 2017 recipe. Llama/GPT-NeoX-style models keep the
same skeleton but swap three parts — this file builds that modern decoder
INLINE (the classic arm comes from src/gpt.py, tested in step 06) and races
both on Tiny Shakespeare, same data, same size, same steps:

  position:  learned embedding ADDED to tokens   ->  none; RoPE ROTATES
             Q/K per head (Su et al. 2021). Dot products then depend only
             on RELATIVE offsets m-n: attention becomes translation-
             equivariant, no absolute index ever enters the model.
  norm:      LayerNorm (subtract mean, divide std, Eq. 4 lineage)
             ->  RMSNorm (Zhang & Sennrich 2019): mean-centering dropped,
             just x/RMS(x) * gain.
  MLP:       GELU, inner width 4x (§3.3)         ->  SwiGLU (Shazeer 2020):
             (silu(x W_gate) * x W_up) W_down. Three matrices, so the
             inner width drops to ~8/3x — param-matched, capacity equal.

LOC exception (like step 09): three ideas + a fair A/B in one file.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attention import causal_mask, scaled_dot_product_attention
from src.data import CharData, load_text
from src.gpt import GPT as ClassicGPT
from src.rope import apply_rope, rope_cache, rotate_half
from src.rmsnorm import RMSNorm
from src.swiglu import SwiGLU

device = "mps" if torch.backends.mps.is_available() else "cpu"

N_LAYER, N_HEAD, N_EMBD = 4, 4, 128  # exactly step 06's scale
BLOCK_SIZE, DROPOUT, STEPS = 256, 0.1, 3000


class ModernGPT(nn.Module):
    """The step 06 stack with the three modern swaps, inline."""

    def __init__(self, vocab_size):
        super().__init__()
        self.block_size = BLOCK_SIZE
        self.tok = nn.Embedding(vocab_size, N_EMBD)  # no pos embedding
        self.blocks = nn.ModuleList(ModernBlock() for _ in range(N_LAYER))
        self.ln_f = RMSNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx):
        x = self.tok(idx)              # position enters only via RoPE
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=1.0, top_k=None):
        """Sample n_new tokens; context cropped to block_size each step."""
        for _ in range(n_new):
            logits = self(idx[:, -BLOCK_SIZE:])[:, -1]
            if top_k is not None:
                kth = logits.topk(top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


class ModernBlock(nn.Module):
    """Pre-norm block: RMSNorm twice, SwiGLU instead of the GELU FFN."""

    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = RMSNorm(N_EMBD), RMSNorm(N_EMBD)
        self.attn = RoPEAttention()
        self.mlp = SwiGLU(N_EMBD, DROPOUT)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class RoPEAttention(nn.Module):
    """Multi-head causal attention, Q/K rotated by position before Eq. 1."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False)
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        cos, sin = rope_cache(BLOCK_SIZE, N_EMBD // N_HEAD)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        h, d = N_HEAD, N_EMBD // N_HEAD
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, h, d).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos,
                                                             self.sin)
        out, _ = scaled_dot_product_attention(q, k, v,
                                              causal_mask(T, x.device))
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


def train_eval(tag, model, data):
    """AdamW for STEPS steps, then 20 val batches averaged -> ppl."""
    torch.manual_seed(1337)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(STEPS):
        x, y = data.batch(data.train, block_size=BLOCK_SIZE)
        loss = F.cross_entropy(model(x).reshape(-1, data.vocab_size),
                               y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        va = sum(F.cross_entropy(model(x).reshape(-1, data.vocab_size),
                                 y.reshape(-1)).item()
                 for _ in range(20)
                 for x, y in [data.batch(data.val, block_size=BLOCK_SIZE,
                                         batch_size=512)]) / 20
    print(f"{tag:<26} val loss {va:.3f} "
          f"(ppl {torch.exp(torch.tensor(va)):.2f})"
          f"  params {sum(p.numel() for p in model.parameters()):,}")
    return model


def main():
    data = CharData(load_text(), device=device)
    print(f"vocab {data.vocab_size} | block {BLOCK_SIZE} | "
          f"{N_LAYER} layers x {N_HEAD} heads x {N_EMBD} | "
          f"refs: step06 learned pos 4.72, sinusoidal 4.63, bigram 11.8")
    classic = train_eval("classic 2017 (step06)",
                         ClassicGPT(data.vocab_size, N_LAYER, N_HEAD,
                                    N_EMBD, BLOCK_SIZE, DROPOUT), data)
    modern = train_eval("modern (RoPE+RMS+SwiGLU)",
                        ModernGPT(data.vocab_size), data)

    start = torch.full((1, 1), data.stoi["\n"], dtype=torch.long,
                       device=device)
    for tag, m in [("classic", classic), ("modern", modern)]:
        out = m.generate(start, 300, temperature=0.8, top_k=40)
        print(f"\n--- sample ({tag}) ---\n{data.decode(out[0].tolist())}")


if __name__ == "__main__":
    main()
