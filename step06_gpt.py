"""Step 06 — Mini-GPT: everything assembled.

Steps 02-05 taught the parts; §3.1 is their assembly — the decoder stack
GPT is built from: token + positional embeddings, n_layer blocks
(attention stream + MLP stream, pre-LN), one final LayerNorm, then a
linear head scoring every vocab item at every position. Four
hyperparameters set the shape — n_layer (depth), n_head, n_embd (width),
block_size (context) — and get real values for the first time. Sampling
gains two knobs: TEMPERATURE divides the logits (<1 sharpens toward the
argmax, >1 flattens toward uniform); TOP-K masks every logit outside the
k best with -inf, so the far tail can never be sampled.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.block import Block
from src.data import CharData, load_text
from src.positional import LearnedPositionalEmbedding, SinusoidalPositionalEmbedding

device = "mps" if torch.backends.mps.is_available() else "cpu"

N_LAYER, N_HEAD, N_EMBD = 4, 4, 128  # the §3.1 hyperparameters, laptop scale
BLOCK_SIZE = 256                      # 16x step 05's context
DROPOUT = 0.1


class GPT(nn.Module):
    """tok + pos embeddings -> N blocks -> final LN -> vocab logits."""

    def __init__(self, vocab_size, sinusoidal=False):
        super().__init__()
        self.block_size = BLOCK_SIZE
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = (SinusoidalPositionalEmbedding(BLOCK_SIZE, N_EMBD)
                    if sinusoidal
                    else LearnedPositionalEmbedding(BLOCK_SIZE, N_EMBD))
        self.blocks = nn.ModuleList(
            Block(N_EMBD, N_HEAD, DROPOUT) for _ in range(N_LAYER))
        self.ln_f = nn.LayerNorm(N_EMBD)  # GPT-2: one final norm
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1),
                                                  device=idx.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=1.0, top_k=None):
        """Autoregressive sampling; context cropped to block_size."""
        for _ in range(n_new):
            logits = self(idx[:, -BLOCK_SIZE:])[:, -1]
            if top_k is not None:  # keep the k best, -inf everything else
                kth = logits.topk(top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


def train_eval(tag, data, sinusoidal=False, steps=3000):
    """AdamW for `steps` steps, then 20 val batches averaged -> ppl."""
    torch.manual_seed(1337)
    model = GPT(data.vocab_size, sinusoidal).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(steps):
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
          f"refs: bigram 11.8, step04 9.19, step05 7.52")
    model = train_eval("mini-gpt, learned pos", data)
    train_eval("mini-gpt, sinusoidal pos", data, sinusoidal=True)

    start = torch.full((1, 1), data.stoi["\n"], dtype=torch.long,
                       device=device)
    for tag, t, k in [("T=1.0, no top-k", 1.0, None),
                      ("T=0.7, top-k 40", 0.7, 40),
                      ("T=1.5, no top-k", 1.5, None)]:
        out = model.generate(start, 400, temperature=t, top_k=k)
        print(f"\n--- sample ({tag}) ---\n{data.decode(out[0].tolist())}")


if __name__ == "__main__":
    main()
