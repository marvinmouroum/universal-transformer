"""Step 07 — BPE: where tokens really come from.

Steps 02-06 treated the vocabulary as given: 65 characters in, one
token each, hand-delivered by CharData. Real models LEARN their tokens.
Byte-pair encoding (Sennrich 2016 — GPT-2's tokenizer family, not in
either paper under review) starts from single characters and repeatedly
rewrites the most frequent adjacent pair as one fresh id: one learned
merge rule per vocabulary entry beyond the alphabet. The payoff is the
context window — at vocab 256, Tiny Shakespeare compresses ~3.5 chars
into one token, so the same block_size 256 sees several times more text
per attention step. The price: perplexity becomes per-TOKEN and is not
comparable across vocabularies; dividing by chars/token restores the
honest comparison to step 06's char model.
"""

import time

import torch
import torch.nn.functional as F

from src.data import TokenData, load_text
from src.gpt import GPT

device = "mps" if torch.backends.mps.is_available() else "cpu"

N_LAYER, N_HEAD, N_EMBD, BLOCK_SIZE, DROPOUT = 4, 4, 128, 256, 0.1
VOCAB_SIZE = 256  # 65 alphabet chars + 191 learned merges


def merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of pair with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Alphabet + ordered merge rules; encode replays them in order."""

    def __init__(self, base_chars, merges):
        self.itos = {i: ch for i, ch in enumerate(base_chars)}
        for (a, b), new in merges:  # every id maps back to its string
            self.itos[new] = self.itos[a] + self.itos[b]
        self.stoi = {ch: i for i, ch in self.itos.items() if len(ch) == 1}
        self.merges = list(merges)

    @classmethod
    def train(cls, text, vocab_size):
        """Greedy: always merge the currently most frequent pair.
        vocab_size is an upper bound — tiny texts may exhaust early."""
        base = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(base)}
        ids = [stoi[c] for c in text]
        merges = []
        for new in range(len(base), vocab_size):
            counts = {}
            for pair in zip(ids, ids[1:]):
                counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            best = max(counts, key=counts.get)
            merges.append((best, new))
            ids = merge(ids, best, new)
        return cls(base, merges)

    def encode(self, text):
        ids = [self.stoi[c] for c in text]
        for (a, b), new in self.merges:
            ids = merge(ids, (a, b), new)
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


def train_eval(tag, data, chars_per_token, steps=3000):
    """AdamW for `steps` steps; report token ppl AND char-normalized ppl."""
    torch.manual_seed(1337)
    model = GPT(data.vocab_size, N_LAYER, N_HEAD, N_EMBD, BLOCK_SIZE,
                DROPOUT).to(device)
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
    print(f"{tag:<26} val loss {va:.3f} (token ppl "
          f"{torch.exp(torch.tensor(va)):.2f})"
          f"  chars/token {chars_per_token:.2f}  char-ppl "
          f"{torch.exp(torch.tensor(va / chars_per_token)):.2f}"
          f"  params {sum(p.numel() for p in model.parameters()):,}")
    return model


def main():
    text = load_text()
    print(f"corpus {len(text):,} chars | alphabet {len(set(text))} | "
          f"vocab {VOCAB_SIZE} | ref: step06 char-level ppl 4.72")
    t0 = time.perf_counter()
    tok = BPETokenizer.train(text, VOCAB_SIZE)
    print(f"learned {len(tok.merges)} merges in "
          f"{time.perf_counter() - t0:.0f}s | first: "
          f"{[tok.itos[new] for _, new in tok.merges[:12]]}")
    ids = tok.encode(text)
    cpt = len(text) / len(ids)
    print(f"compression {cpt:.2f} chars/token -> block {BLOCK_SIZE} "
          f"covers ~{cpt * BLOCK_SIZE:.0f} chars of context "
          f"(char model: {BLOCK_SIZE})")
    model = train_eval("mini-gpt on BPE tokens", TokenData(ids, device), cpt)

    start = torch.tensor([tok.encode("\n")], dtype=torch.long, device=device)
    out = model.generate(start, 400, temperature=0.8, top_k=50)
    print(f"\n--- sample (T=0.8, top-k 50, 400 tokens "
          f"~ {400 * cpt:.0f} chars) ---\n{tok.decode(out[0].tolist())}")


if __name__ == "__main__":
    main()
