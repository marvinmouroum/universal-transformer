"""Step 02 — Bigram language model: the baseline every later step must beat.

A bigram model predicts the next token from EXACTLY one preceding token.
No attention, no context — just a lookup table token -> logits over the vocab.
Its perplexity is the reference number we measure later steps against.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import CharData, load_text

torch.manual_seed(1337)
device = "mps" if torch.backends.mps.is_available() else "cpu"

# --- data: character-level, so vocab = set of distinct characters -----------
data = CharData(load_text(), device=device)
vocab_size = data.vocab_size
train_data, val_data = data.train, data.val


def get_batch(source, batch_size=256):
    """Bigram context length = 1: input is token i, target is token i+1."""
    return data.batch(source, block_size=1, batch_size=batch_size)


# --- model: the entire bigram LM is one embedding table ---------------------
class Bigram(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.logits = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx):
        return self.logits(idx)  # (B, 1, V): row of next-token logits


model = Bigram(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)


@torch.no_grad()
def perplexity(source):
    x, y = get_batch(source, batch_size=2048)
    logits = model(x).squeeze(1)
    loss = F.cross_entropy(logits, y.squeeze(1))
    return loss.item(), torch.exp(loss).item()


def generate(model, prompt="\n", n=300):
    idx = torch.tensor([[data.stoi[prompt[-1]]]], device=device)
    out = []
    for _ in range(n):
        probs = F.softmax(model(idx)[:, -1], dim=-1)  # (1, V)
        idx = torch.multinomial(probs, 1)
        out.append(data.itos[idx.item()])
    return prompt + "".join(out)


# --- the one number this repo is built around: the bigram baseline ----------
init_val_loss, init_ppl = perplexity(val_data)
print(f"vocab: {vocab_size} chars | uniform guess = ln({vocab_size}) "
      f"= {torch.log(torch.tensor(float(vocab_size))):.3f} nats")
print(f"before training: val loss {init_val_loss:.3f} | ppl {init_ppl:.1f}")

for step in range(3000):
    x, y = get_batch(train_data)
    loss = F.cross_entropy(model(x).squeeze(1), y.squeeze(1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 500 == 0 or step == 2999:
        tr_loss, tr_ppl = perplexity(train_data)
        va_loss, va_ppl = perplexity(val_data)
        print(f"step {step:4d} | train {tr_loss:.3f} (ppl {tr_ppl:.1f}) "
              f"| val {va_loss:.3f} (ppl {va_ppl:.1f})")

print("\n--- sample from the trained bigram model ---")
print(generate(model))
