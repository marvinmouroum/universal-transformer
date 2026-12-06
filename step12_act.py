"""Step 12 — Adaptive Computation Time: every position decides when to stop.

Step 11 ran its shared block a fixed number of times. ACT (Graves 2016,
Eqs. 5-13; UT §2.2) gives each position a halting unit: after every pass
it emits h = sigmoid(W_h H + b_h). The first pass whose running sum of h
reaches 1 - eps is the last one, and its weight is the remainder
R = 1 - sum of the earlier h. The output is the weighted mean of the
passes, and the ponder cost N + R is added to the loss, so halting early
pays. Proof of the shape: two tasks trained short and tested long
(UT §3.4), the paper's copy task and an in-context lookup, each with
randomized position offsets.
"""

import argparse
from functools import partial
from time import perf_counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.gpt import GPT
from src.positional import OffsetSinusoidalPositionalEmbedding
from src.tasks import TASKS
from src.universal import UniversalGPT

# Justified exception per WORKFLOW.md: halting AND a length-generalization
# study (two tasks, four arms, five test sizes each) are both this step's
# scope, so it runs over 100 substantive lines; the tasks and their scorers
# live in src/tasks.py.
N_HEAD, N_EMBD, MAX_STEPS, SYMBOLS, BATCH = 4, 64, 8, 16, 64
VOCAB, MAX_POS, OFFSETS = 3 + SYMBOLS, 192, 48
TAU, HALT_BIAS, EPS = 1e-2, -2.0, 0.01  # ponder weight, first halting bias, threshold
POS = OffsetSinusoidalPositionalEmbedding(MAX_POS, N_EMBD)  # one table shared by all arms
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def halting_weights(scores, eps=EPS):
    """Eqs. 6-8, 13: scores (B, steps, T) -> weights, steps N, remainder R."""
    before = F.pad(scores.cumsum(1)[:, :-1], (0, 0, 1, 0))  # sum of the earlier h, pass by pass
    done = before >= 1 - eps  # halted before this pass
    last = torch.cat([done[:, 1:], ~done[:, -1:]], 1) & ~done  # the halting pass, or the cap
    w = torch.where(last, 1 - before, scores.masked_fill(done, 0))
    return w, (~done).to(scores.dtype).sum(1), (w * last).sum(1)


class UniversalACT(nn.Module):
    """Step 11's shared block plus a halting unit: positions halt on their own."""

    def __init__(self, vocab_size, max_steps):
        super().__init__()
        self.core = UniversalGPT(vocab_size, max_steps, N_HEAD, N_EMBD, MAX_POS,
                                 step_encoding=False, max_steps=MAX_STEPS)
        self.core.pos = POS
        self.halt = nn.Linear(N_EMBD, 1)  # W_h, b_h (Eq. 5)
        nn.init.constant_(self.halt.bias, HALT_BIAS)  # negative: start out pondering

    def forward(self, idx, dynamic=False):
        core, states, signals = self.core, [], []
        h = core.tok(idx) + core.pos(torch.arange(idx.size(1), device=idx.device))
        for _ in range(core.n_steps):
            h = core.block(h)  # the same weights at every pass
            states.append(h)
            signals.append(torch.sigmoid(self.halt(h)).squeeze(-1))
            if dynamic and (torch.stack(signals).sum(0) >= 1 - EPS).all():
                break  # every position halted: later passes would get weight 0
        w, steps, remainder = halting_weights(torch.stack(signals, 1))
        out = (torch.stack(states, 1) * w[..., None]).sum(1)  # Eq. 9
        return core.head(core.ln_f(out)), steps, remainder


class Fixed(nn.Module):
    """A fixed-depth model in the same contract: constant steps, no remainder."""

    def __init__(self, net):
        super().__init__()
        self.net, self.depth = net, len(net.blocks) if hasattr(net, "blocks") else net.n_steps

    def forward(self, idx, dynamic=False):
        return self.net(idx), torch.full(idx.shape, float(self.depth), device=idx.device), None


def arms():
    """Untied reference, Step 11's model at two fixed depths, and dynamic halting."""
    def make(arch, n):
        if arch == "act":
            return UniversalACT(VOCAB, n)
        net = (GPT(VOCAB, n, N_HEAD, N_EMBD, MAX_POS) if arch == "classic" else
               UniversalGPT(VOCAB, n, N_HEAD, N_EMBD, MAX_POS, step_encoding=False, max_steps=MAX_STEPS))
        net.pos = POS
        return Fixed(net)
    return [(f"{a}-{n}", partial(make, a, n))
            for a, n in (("classic", 4), ("shared", 2), ("shared", 8), ("act", 8))]


def objective(model, x, y, scored):  # Eq. 12: the task loss, plus for ACT every position's ponder cost
    logits, n, remainder = model(x)
    loss = F.cross_entropy(logits[scored], y[scored])
    return loss if remainder is None else loss + TAU * (n + remainder).mean()


def report(task, model, size, rng, greedy=True):
    """Token accuracy, sequence accuracy, mean passes (all / with a target / without one) and
    where positions halt. Positions without a target feel only the ponder cost."""
    POS.offset = None  # evaluate from position 0
    token, seq, steps, scored = task.evaluate(lambda x, dynamic: model(x, dynamic)[:2],
                                              size, SYMBOLS, rng, DEVICE, greedy)
    mean = lambda mask: steps[mask].mean().item()  # noqa: E731
    share = torch.bincount(steps.long().flatten(), minlength=1)[1:] / steps.numel()
    halt = {n + 1: float(p) for n, p in enumerate(share.tolist()) if p}  # passes taken -> share of positions
    return token, seq, steps.mean().item(), mean(scored), mean(~scored), halt


def train_eval(make_model, seed, steps, task):
    """Train one arm on one task, then score it on every test size on rows shared by all arms."""
    torch.manual_seed(seed)  # initialization only; data has its own generator
    model = make_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng, curve, start = torch.Generator().manual_seed(seed), [], perf_counter()
    for step in range(1, steps + 1):
        x, y, scored, shift = (t.to(DEVICE) for t in task.sample(BATCH, SYMBOLS, rng, OFFSETS))
        POS.offset = shift  # UT §3.4: random start positions
        loss = objective(model, x, y, scored)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 4) == 0:
            token, _, n, *_ = report(task, model, task.tests[0], rng, greedy=False)
            curve.append(f"{step}:{token:.3f}" + (f"/{n:.2f}" if isinstance(model, UniversalACT) else ""))
    model.eval()
    rng = torch.Generator().manual_seed(1729)  # the same evaluation rows for every arm and seed
    results = [report(task, model, size, rng) for size in task.tests]
    params = sum(p.numel() for p in model.parameters())
    return curve, params, perf_counter() - start, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--tasks", nargs="+", default=[t.name for t in TASKS],
                        choices=[t.name for t in TASKS])
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()
    globals()["DEVICE"] = args.device
    if args.steps < 1:
        parser.error("steps must be positive")
    for task in TASKS:
        if task.name not in args.tasks:
            continue
        print(f"torch {torch.__version__} | {args.device} | {task.name}: train size {task.train}, "
              f"{SYMBOLS} symbols | train {args.steps} x batch {BATCH}", flush=True)
        for seed in args.seeds:
            for tag, make_model in arms():
                curve, params, secs, results = train_eval(make_model, seed, args.steps, task)
                print(f"{seed} {task.name:<6} {tag:<10} curve {' '.join(curve)} | params {params:,} | "
                      f"train {secs:.2f}s", flush=True)
                for size, (token, seq, all_, scored, unscored, halt) in zip(task.tests, results):
                    print(f"{seed} {task.name:<6} {tag:<10} {task.label(size)} | tokens {token:.4f} "
                          f"seq {seq:.4f} | steps all {all_:.2f} scored {scored:.2f} "
                          f"unscored {unscored:.2f} | halt "
                          + " ".join(f"{n}:{p:.3f}" for n, p in halt.items()), flush=True)


if __name__ == "__main__":
    main()
