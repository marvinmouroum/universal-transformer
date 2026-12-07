"""Algorithmic toy tasks for the length-generalization test (step 12).

UT v3 Sec. 3.4 trains on short algorithmic sequences and evaluates on much
longer ones. Two decoder-only tasks serve as the toy counterpart.

Lookup (`chain_walk`). One row of a batch is

    k1 v1 .. kP vP  GO  w0 w1 .. wL

where the leading 2P tokens are a shuffled dictionary: k_i -> v_i is a
random successor map on P distinct symbols, and the walk follows it,
w_{i+1} = next(w_i). Predicting w_{i+1} needs no arithmetic, only a
lookup of the current symbol in the dictionary; every walk position with
a successor is scored, so the lookup circuit gets dense supervision.
Nothing in the dictionary predicts its own successor, so those positions
carry no loss.

There is deliberately NO end-of-walk target. A pilot that scored EOS
after wL cut token accuracy at twice the training length from 0.99 to
0.44: an end marker rewards knowing how far the walk is from GO, which
is exactly the length a generalization test varies.

Copy (`copy_rows`) is the paper's first algorithmic task in decoder-only
form: x = [w0 .. w(L-1), GO, w0 .. w(L-1)]. GO predicts w0 and each
copied wj predicts w(j+1).

`offsets` starts every row at a random EVEN position drawn from
0, 2, .. 2*(offsets - 1): the paper's "positions starting with randomized
offsets", so a model cannot solve a task from absolute positions. The
offsets are even so the alternating key/value layout of the lookup keeps
the same position parity in every row; odd offsets flip it.

Each task is scored the same way: token accuracy over the scored
positions, teacher-forced, and the fraction of rows whose greedy
continuation of the whole target is exact. The scorers also return the
scored mask. A position without a target gets no task gradient at its
halting unit, so when passes per position are reported, scored and
unscored positions are kept apart.
"""

import torch

PAD, EOS, GO = 0, 1, 2  # conventional special-token layout; EOS is reserved, no task emits it
N_ROWS = 1024  # evaluation rows per test size; tests shrink it


def _rows(n):  # read at call time so tests can shrink the default
    return N_ROWS if n is None else n


def _shift(batch, offsets, generator):
    if offsets:
        return torch.randint(offsets, (batch,), generator=generator) * 2
    return torch.zeros(batch, dtype=torch.long)


def chain_walk(batch, pairs, length, symbols, generator, offsets=0):
    """Returns (x, y, scored, shift) on the CPU, drawn from `generator`.

    x       int64 (B, 2*pairs + 2 + length) input tokens
    y       same shape, next-token targets (PAD, unscored, after wL)
    scored  bool, True on w0 .. w(L-1): every position whose successor exists
    shift   int64 (B,), the position offset of each row (zeros if `offsets` is 0)
    """
    if pairs > symbols:
        raise ValueError(f"{pairs} pairs need at least {pairs} symbols, not {symbols}")
    rows = torch.arange(batch)
    drawn = torch.rand(batch, symbols, generator=generator).argsort(1)[:, :pairs]
    keys, _ = (drawn + 3).sort(1)  # (B, P): P distinct symbols per row, ascending
    nxt = torch.randint(pairs, (batch, pairs), generator=generator)  # key #i -> key #nxt[b, i]
    order = torch.argsort(torch.rand(batch, pairs, generator=generator), dim=1)
    at = torch.randint(pairs, (batch,), generator=generator)
    walk = [at]
    for _ in range(length):
        at = nxt[rows, at]
        walk.append(at)
    body = torch.stack([keys.gather(1, order), keys.gather(1, nxt.gather(1, order))], 2)
    x = torch.cat([body.reshape(batch, 2 * pairs), torch.full((batch, 1), GO),
                   keys.gather(1, torch.stack(walk, 1))], 1)
    y = torch.cat([x[:, 1:], torch.full((batch, 1), PAD)], 1)
    scored = torch.zeros_like(x, dtype=torch.bool)
    scored[:, 2 * pairs + 1:-1] = True
    return x, y, scored, _shift(batch, offsets, generator)


def copy_rows(batch, length, symbols, generator, offsets=0):
    """Returns (x, y, scored, shift): a random string, GO, the same string again.

    x       int64 (B, 2*length + 1)
    y       same shape, next-token targets (PAD, unscored, after the copy)
    scored  bool, True on GO and the copy except its last token
    shift   int64 (B,), the position offset of each row
    """
    w = torch.randint(3, 3 + symbols, (batch, length), generator=generator)
    x = torch.cat([w, torch.full((batch, 1), GO), w], 1)
    y = torch.cat([x[:, 1:], torch.zeros(batch, 1, dtype=torch.long)], 1)
    scored = torch.zeros_like(x, dtype=torch.bool)
    scored[:, length:-1] = True
    return x, y, scored, _shift(batch, offsets, generator)


@torch.no_grad()
def _greedy(forward, ctx, n_new):
    """Append n_new argmax tokens to the prompt `ctx`; forward(x, dynamic)
    may halt early while decoding."""
    for _ in range(n_new):
        ctx = torch.cat([ctx, forward(ctx, True)[0][:, -1].argmax(-1)[:, None]], 1)
    return ctx[:, -n_new:]


@torch.no_grad()
def _teacher_forced(forward, x, y, scored):
    logits, steps = forward(x, False)
    return (logits[scored].argmax(-1) == y[scored]).float().mean().item(), steps, scored


@torch.no_grad()
def walk_accuracy(forward, pairs, length, symbols, generator, device="cpu", greedy=True, n=None):
    """Score a model on the lookup. `forward(x, dynamic)` returns (logits,
    steps per position or None); `dynamic=True` lets a model with
    per-position halting stop early. Returns
      token   accuracy over the scored walk positions, teacher-forced
      seq     fraction of rows whose greedy continuation w1 .. wL of the
              dictionary + GO + w0 prompt is exact (None with greedy=False)
      steps   the per-position step matrix of the teacher-forced pass
      scored  which positions have a target
    """
    x, y, scored, _ = (t.to(device) for t in chain_walk(_rows(n), pairs, length, symbols, generator))
    token, steps, scored = _teacher_forced(forward, x, y, scored)
    if not greedy:
        return token, None, steps, scored
    seq = (_greedy(forward, x[:, :2 * pairs + 2], length) == x[:, 2 * pairs + 2:])
    return token, seq.all(1).float().mean().item(), steps, scored


@torch.no_grad()
def copy_accuracy(forward, length, symbols, generator, device="cpu", greedy=True, n=None):
    """Score a model on copy, with the same four results as `walk_accuracy`:
    the sequence is exact when the greedy copy of the whole string is."""
    x, y, scored, _ = (t.to(device) for t in copy_rows(_rows(n), length, symbols, generator))
    token, steps, scored = _teacher_forced(forward, x, y, scored)
    if not greedy:
        return token, None, steps, scored
    seq = (_greedy(forward, x[:, :length + 1], length) == x[:, :length])
    return token, seq.all(1).float().mean().item(), steps, scored


class Task:
    """One toy task: its training size, test sizes, row generator, scorer and
    a label for a test size."""

    def __init__(self, name, train, tests, rows, score, label):
        self.name, self.train, self.tests, self.rows, self.score = name, train, tests, rows, score
        self.label = label

    def sample(self, batch, symbols, generator, offsets=0):
        """One training batch at the training size."""
        return self.rows(batch, *self.train, symbols, generator, offsets)

    def evaluate(self, forward, size, symbols, generator, device="cpu", greedy=True):
        """(token accuracy, sequence accuracy, step matrix, scored mask) on the evaluation rows."""
        return self.score(forward, *size, symbols, generator, device, greedy)


LOOKUP = Task("lookup", (5, 5), [(5, 5), (8, 8), (12, 12), (16, 30), (16, 60)],
              chain_walk, walk_accuracy, lambda size: f"pairs {size[0]:2d} length {size[1]:2d}")
COPY = Task("copy", (5,), [(5,), (8,), (12,), (30,), (60,)],
            copy_rows, copy_accuracy, lambda size: f"length {size[0]:2d}")
TASKS = (LOOKUP, COPY)
