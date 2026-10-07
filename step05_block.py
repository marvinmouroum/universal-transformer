"""Step 05 — The Transformer block: the standard architecture unit.

Attention gathers information BETWEEN positions; the block (Vaswani 2017,
§3.1, §3.3) adds what each position does ALONE: a small MLP on every vector.
The standard unit = attention + MLP, each wrapped in residual + LayerNorm.
We use GPT's PRE-LN form, x + Sublayer(LayerNorm(x)) — the paper's 2017
post-LN is compared in the step report. Stacking N blocks builds depth:
block 1 writes coarse features into the stream, block 2 refines them.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import CharData, load_text
from src.multihead import MultiHeadAttention

device = "mps" if torch.backends.mps.is_available() else "cpu"

BLOCK_SIZE = 16
N_EMBD = 32
N_HEAD = 4
N_LAYER = 2     # how many blocks stacked on top of each other
DROPOUT = 0.1   # randomly zero 10% of MLP activations during training


class Block(nn.Module):
    """Pre-LN block: two residual streams, one around attention, one MLP."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # §3.3: inner layer widens 4x
            nn.GELU(),                      # smooth nonlinearity per position
            nn.Dropout(DROPOUT),
            nn.Linear(4 * n_embd, n_embd),  # project back to stream width
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # talk BETWEEN positions...
        x = x + self.mlp(self.ln2(x))   # ...then think ABOUT each position
        return x


class BlockLM(nn.Module):
    """tok + pos embeddings -> N stacked blocks -> final LN -> logits."""

    def __init__(self, vocab_size, n_layer):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK_SIZE, N_EMBD)  # §3.5, step 04
        self.blocks = nn.Sequential(
            *[Block(N_EMBD, N_HEAD) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(N_EMBD)  # GPT-2: norm the stream once at the end
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx):
        x = self.tok(idx)
        x = x + self.pos(torch.arange(idx.size(1), device=idx.device))
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.head(x)


def train_eval(tag, vocab_size, data, n_layer, dropout=None, steps=3000):
    """AdamW for `steps` steps, then 20 val batches averaged -> ppl."""
    torch.manual_seed(1337)
    model = BlockLM(vocab_size, n_layer).to(device)
    if dropout is not None:
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = dropout
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x, y = data.batch(data.train, block_size=BLOCK_SIZE)
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        losses = [F.cross_entropy(
            model(x).reshape(-1, vocab_size), y.reshape(-1)).item()
            for _ in range(20)
            for x, y in [data.batch(data.val, block_size=BLOCK_SIZE,
                                    batch_size=512)]]
    va = sum(losses) / len(losses)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{tag:<28} val loss {va:.3f} (ppl {torch.exp(torch.tensor(va)):.2f})"
          f"  params {n_params:,}")
    return model


def main():
    data = CharData(load_text(), device=device)
    print(f"vocab {data.vocab_size} | block {BLOCK_SIZE} | {N_HEAD} heads | "
          f"refs: bigram 11.8, step03 11.9, step04 9.1")
    model = train_eval(f"{N_LAYER} blocks (this step)", data.vocab_size, data,
                       n_layer=N_LAYER)
    train_eval("1 block", data.vocab_size, data, n_layer=1)

    idx = torch.full((1, 1), data.stoi["\n"], dtype=torch.long, device=device)
    out = []
    model.eval()
    for _ in range(300):
        logits = model(idx[:, -BLOCK_SIZE:])[:, -1]
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        out.append(data.itos[idx[0, -1].item()])
    print("\n--- sample ---\n" + "".join(out))


if __name__ == "__main__":
    main()
