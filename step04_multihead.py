"""Step 04 — Multi-head attention: why heads? why position?

Step 03 squeezed the whole context into ONE 32-dim head. Eqs. 2-4
(Vaswani 2017, §3.2.2) run h heads in PARALLEL SUBSPACES and concat:
MultiHead(x) = Concat(head_1(x)..head_h(x)) · W^O — different heads can
track different relations at once. Attention itself is permutation-
invariant (Eq. 1 is a weighted average over a SET), so order must be
injected: learned positional embeddings (§3.5). A residual connection
(x + attn(x)) lets the raw signal survive the attention rewrite.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import CharData, load_text

device = "mps" if torch.backends.mps.is_available() else "cpu"

BLOCK_SIZE = 16
N_EMBD = 32
N_HEAD = 4  # 4 heads x d_head 8 = 32: same total width as step 03's one head
D_HEAD = N_EMBD // N_HEAD


class Head(nn.Module):
    """Eq. 1 inside ONE subspace — step 03's head, narrowed to d_head = 8."""

    def __init__(self, n_embd, d_head):
        super().__init__()
        self.query = nn.Linear(n_embd, d_head, bias=False)
        self.key = nn.Linear(n_embd, d_head, bias=False)
        self.value = nn.Linear(n_embd, d_head, bias=False)

    def forward(self, x):
        T, d = x.size(1), self.key.out_features
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / d ** 0.5  # Eq. 1, scaled
        future = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                       device=x.device), diagonal=1)
        return F.softmax(scores.masked_fill(future, float("-inf")), -1) @ v


class MultiHeadAttention(nn.Module):
    """Eqs. 2-4: h heads in parallel, concat, then W^O mixes their finds."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.heads = nn.ModuleList(
            Head(n_embd, n_embd // n_head) for _ in range(n_head))
        self.proj = nn.Linear(n_embd, n_embd)  # W^O: heads can combine

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class MultiHeadLM(nn.Module):
    """tok + pos embeddings -> multi-head attention (+ residual) -> logits."""

    def __init__(self, vocab_size, use_positions=True):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK_SIZE, N_EMBD) if use_positions else None
        self.attn = MultiHeadAttention(N_EMBD, N_HEAD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx):
        x = self.tok(idx)
        if self.pos is not None:  # §3.5: without this, Eq. 1 ignores order
            x = x + self.pos(torch.arange(idx.size(1), device=idx.device))
        x = x + self.attn(x)  # residual: keep the untransformed signal
        return self.head(x)


def train_eval(tag, vocab_size, data, use_positions=True, steps=3000):
    """AdamW for `steps` steps, then one big val batch -> loss/perplexity."""
    torch.manual_seed(1337)
    model = MultiHeadLM(vocab_size, use_positions).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x, y = data.batch(data.train, block_size=BLOCK_SIZE)
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        x, y = data.batch(data.val, block_size=BLOCK_SIZE, batch_size=512)
        va = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
    print(f"{tag:<26} val loss {va:.3f} (ppl {torch.exp(va):.1f})")
    return model


def main():
    data = CharData(load_text(), device=device)
    print(f"vocab {data.vocab_size} | block {BLOCK_SIZE} | {N_HEAD} heads x "
          f"{D_HEAD} | refs: bigram ppl 11.8, step03 1-head ppl 11.9")
    model = train_eval("multi-head + learned pos", data.vocab_size, data)
    train_eval("same, NO positions", data.vocab_size, data,
               use_positions=False)

    idx = torch.full((1, 1), data.stoi["\n"], dtype=torch.long, device=device)
    out = []
    for _ in range(300):
        logits = model(idx[:, -BLOCK_SIZE:])[:, -1]
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        out.append(data.itos[idx[0, -1].item()])
    print("\n--- sample ---\n" + "".join(out))


if __name__ == "__main__":
    main()
