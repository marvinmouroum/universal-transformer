"""Step 11 — reuse one classic GPT block across depth, not across tokens.

All positions update together at each refinement step; steps run in order.
The learned depth vector is added before every call to the shared block.
"""

import argparse
import math
from functools import partial
from time import perf_counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.block import Block
from src.data import FALLBACK, CharData, load_text
from src.gpt import GPT
from src.positional import LearnedPositionalEmbedding

N_HEAD, N_EMBD, BLOCK_SIZE, DROPOUT = 4, 128, 256, 0.1


class UniversalGPT(nn.Module):
    def __init__(self, vocab_size, n_steps, n_head, n_embd, block_size,
                 dropout=0.0, *, step_encoding=True, max_steps=8):
        super().__init__()
        if not 1 <= n_steps <= max_steps:
            raise ValueError("n_steps must be between 1 and max_steps")
        self.n_steps = n_steps
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = LearnedPositionalEmbedding(block_size, n_embd)
        self.block = Block(n_embd, n_head, dropout)
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        # Both depth arms own eight rows; the four-step arm only reads four.
        self.step = nn.Embedding(max_steps, n_embd) if step_encoding else None

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for t in range(self.n_steps):
            if self.step is not None:
                x = x + self.step.weight[t]  # same vector at every position
            x = self.block(x)                # same weights at every depth
        return self.head(self.ln_f(x))


def arms(vocab_size):
    narrow = (N_HEAD, N_EMBD, BLOCK_SIZE, DROPOUT)
    wide = (8, 248, BLOCK_SIZE, DROPOUT)
    return [
        ("classic-4", partial(GPT, vocab_size, 4, *narrow)),
        ("classic-1", partial(GPT, vocab_size, 1, *narrow)),
        ("shared-4+step", partial(UniversalGPT, vocab_size, 4, *narrow)),
        ("shared-8+step", partial(UniversalGPT, vocab_size, 8, *narrow)),
        ("shared-4", partial(UniversalGPT, vocab_size, 4, *narrow, step_encoding=False)),
        *((f"wide-{t}", partial(UniversalGPT, vocab_size, t, *wide, step_encoding=False))
          for t in (1, 2, 4, 8)),
        ("wide-8+step", partial(UniversalGPT, vocab_size, 8, *wide)),
    ]


def train_eval(make_model, data, seed, steps, batch_size, val_batches):
    torch.manual_seed(seed)  # initialization + dropout; never used for batching
    model = make_model().to(data.device)
    train_rng = torch.Generator(device="cpu").manual_seed(seed)
    val_rng = torch.Generator(device="cpu").manual_seed(1729)  # fixed across seeds too
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def loss_on(split, rng):
        x, y = data.batch(split, BLOCK_SIZE, batch_size, generator=rng)
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

    start = perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss_on(data.train, train_rng).backward()
        opt.step()
    model.eval()
    with torch.no_grad():  # .item() waits for the device before stopping the timer
        val = sum(loss_on(data.val, val_rng).item() for _ in range(val_batches)) / val_batches
    return val, sum(p.numel() for p in model.parameters()), perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.val_batches) < 1:
        parser.error("steps, batch size and validation batches must be positive")
    text = load_text()
    if text == FALLBACK:
        raise SystemExit("Tiny Shakespeare not available; refusing the offline toy corpus")
    data = CharData(text, device=args.device)
    print(f"torch {torch.__version__} | {args.device} | {len(text):,} chars | "
          f"{data.vocab_size} vocab | train {args.steps} and val {args.val_batches} "
          f"batches of {args.batch_size} × {BLOCK_SIZE}", flush=True)
    for seed in args.seeds:
        for tag, make in arms(data.vocab_size):
            val, params, secs = train_eval(make, data, seed, args.steps,
                                           args.batch_size, args.val_batches)
            print(f"{seed} {tag:<15} val {val:.8f} ppl {math.exp(val):.6f} "
                  f"params {params:,} time {secs:.2f}s", flush=True)


if __name__ == "__main__":
    main()
