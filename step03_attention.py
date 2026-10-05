"""Step 03 — Single-head causal self-attention: the core mechanism.

Step 02 saw exactly ONE character back. Attention (Vaswani 2017, §3.2.1,
Eq. 1) lets every position gather from ALL previous positions, weighted by
relevance: Attention(Q,K,V) = softmax(QK^T/sqrt(d_k))·V.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import CharData, load_text

device = "mps" if torch.backends.mps.is_available() else "cpu"

BLOCK_SIZE = 16  # how far back every position may look (step 02: exactly 1)
N_EMBD = 32      # token embedding width
D_HEAD = 32      # head width; Eq. 1 scales scores by sqrt(d_k)


# --- Eq. 1, single head, with a causal mask ---------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, d_head):
        super().__init__()
        self.query = nn.Linear(n_embd, d_head, bias=False)  # what do I seek?
        self.key = nn.Linear(n_embd, d_head, bias=False)    # what do I contain?
        self.value = nn.Linear(n_embd, d_head, bias=False)  # what do I hand over?

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)      # (B,T,D)
        scores = q @ k.transpose(-2, -1) / D_HEAD ** 0.5         # (B,T,T) Eq. 1
        future = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                       device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))  # before softmax!
        weights = F.softmax(scores, dim=-1)                 # rows sum to 1
        return weights @ v                                  # (B,T,D)


class AttentionLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.attn = CausalSelfAttention(N_EMBD, D_HEAD)
        self.head = nn.Linear(D_HEAD, vocab_size)

    def forward(self, idx):
        return self.head(self.attn(self.tok(idx)))  # (B,T,V) next-char logits


def main():
    torch.manual_seed(1337)
    data = CharData(load_text(), device=device)
    vocab_size = data.vocab_size
    model = AttentionLM(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def get_batch(source, batch_size=64):
        """Context = BLOCK_SIZE chars; target = the same window shifted by 1."""
        return data.batch(source, block_size=BLOCK_SIZE, batch_size=batch_size)

    @torch.no_grad()
    def perplexity(source, batch_size=512):
        x, y = get_batch(source, batch_size)
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        return loss.item(), torch.exp(loss).item()

    print(f"vocab {vocab_size} | block_size {BLOCK_SIZE} | d_head {D_HEAD}")
    print("reference: uniform ln(65)=4.17 | bigram baseline val 2.47 (ppl 11.8)")
    for step in range(3000):
        x, y = get_batch(data.train)
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == 2999:
            tr_loss, tr_ppl = perplexity(data.train)
            va_loss, va_ppl = perplexity(data.val)
            print(f"step {step:4d} | train {tr_loss:.3f} (ppl {tr_ppl:.1f}) "
                  f"| val {va_loss:.3f} (ppl {va_ppl:.1f})")

    idx = torch.full((1, 1), data.stoi["\n"], dtype=torch.long, device=device)
    out = []
    for _ in range(300):
        logits = model(idx[:, -BLOCK_SIZE:])[:, -1]  # crop to context window
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        out.append(data.itos[idx[0, -1].item()])
    print("\n--- sample from the attention model ---")
    print("".join(out))


if __name__ == "__main__":
    main()
