"""Step 03 — Single-head causal self-attention: the core mechanism.

Step 02 saw exactly ONE character back. Attention (Vaswani 2017, §3.2.1,
Eq. 1) lets every position gather from ALL previous positions, weighted by
relevance: Attention(Q,K,V) = softmax(QK^T/sqrt(d_k))·V.
"""

import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
            "master/data/tinyshakespeare/input.txt")
FALLBACK = ("To be, or not to be, that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune.\n" * 40)

torch.manual_seed(1337)
device = "mps" if torch.backends.mps.is_available() else "cpu"

BLOCK_SIZE = 16  # how far back every position may look (step 02: exactly 1)
N_EMBD = 32      # token embedding width
D_HEAD = 32      # head width; Eq. 1 scales scores by sqrt(d_k)

# --- same character-level data setup as step 02 -----------------------------
try:
    text = urllib.request.urlopen(DATA_URL, timeout=15).read().decode("utf-8")
except OSError:
    text = FALLBACK

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long, device=device)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]


def get_batch(source, batch_size=64):
    """Context = BLOCK_SIZE chars; target = the same window shifted by 1."""
    ix = torch.randint(len(source) - BLOCK_SIZE, (batch_size,), device=device)
    x = torch.stack([source[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([source[i + 1:i + 1 + BLOCK_SIZE] for i in ix])
    return x, y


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


model = AttentionLM(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


@torch.no_grad()
def perplexity(source, batch_size=512):
    x, y = get_batch(source, batch_size)
    loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
    return loss.item(), torch.exp(loss).item()


print(f"vocab {vocab_size} | block_size {BLOCK_SIZE} | d_head {D_HEAD}")
print("reference: uniform ln(65)=4.17 | bigram baseline val 2.47 (ppl 11.8)")
for step in range(3000):
    x, y = get_batch(train_data)
    loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 500 == 0 or step == 2999:
        tr_loss, tr_ppl = perplexity(train_data)
        va_loss, va_ppl = perplexity(val_data)
        print(f"step {step:4d} | train {tr_loss:.3f} (ppl {tr_ppl:.1f}) "
              f"| val {va_loss:.3f} (ppl {va_ppl:.1f})")

idx = torch.full((1, 1), stoi["\n"], dtype=torch.long, device=device)
out = []
for _ in range(300):
    logits = model(idx[:, -BLOCK_SIZE:])[:, -1]  # crop to context window
    idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
    out.append(itos[idx[0, -1].item()])
print("\n--- sample from the attention model ---")
print("".join(out))
