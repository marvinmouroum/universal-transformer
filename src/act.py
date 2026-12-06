"""Adaptive Computation Time (ACT) for the shared block.

Grounded in Graves (2016), arXiv:1603.08983, Eqs. 5-13. Universal
Transformers (UT v3 Sec. 2.2) attach ACT to every position of the shared
block: each position learns how many passes of the SAME block it needs.

    h_n = sigmoid(W_h s_n + b_h)         (5)   halting unit on the n-th state
    N   = min{M, min{n : sum_{i<=n} h_i >= 1 - eps}}   (7, 13)
    R   = 1 - sum_{n<N} h_n              (8)   remainder
    p_n = h_n for n < N,  p_N = R        (6)   halting probabilities
    s   = sum_n p_n s_n                  (9)   mean-field state
    rho = N + R                          (10)  ponder cost, weight tau in the loss (12)

`halting_weights` is Eqs. 6-8 and 13 for a whole unroll at once; the
gradient of the ponder cost is Eq. 14 (treating N as constant): -1 for
every h_n with n < N, 0 for the halting pass.

Deviations from the UT paper's own reference listing (Appendix C), which
implements ACT differently. We follow Graves' equations: the signal is read
AFTER each pass (Eq. 5) where the listing reads it before, and the output is
the plain weighted mean (Eq. 9) where the listing blends passes geometrically
(`w * new + (1 - w) * previous`). The listing also halts on a strict `>` at a
free threshold and gives no remainder at the cap. As in the listing, attention
always reads the raw pass states: a halted position keeps changing for its
neighbours, so Sec. 2.2's "its state is simply copied" is not implemented.
`eps` is Graves' 0.01. As in Step 11, the block is the causal pre-LN GPT
block, without a position-and-time embedding.

Halting weights only gate a position's OWN output. A position with no target
therefore gets no task gradient at its halting unit and feels nothing but
the ponder cost.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.universal import UniversalGPT


def halting_weights(scores, eps=0.01):
    """Eqs. 6-8 and 13 for an unrolled batch.

    scores: (B, steps, T) halting signals h_n, one slice per pass.
    Returns
      weights   (B, steps, T)  p_n per pass; sums to 1 over steps
      steps     (B, T)         N per position (a float tensor)
      remainder (B, T)         R per position: the weight of the halting pass
    A position that never reaches 1 - eps runs to the cap and gives the
    remaining budget to the last pass (Eq. 13 with N = M).
    """
    before = F.pad(scores.cumsum(1)[:, :-1], (0, 0, 1, 0))    # sum of the earlier h, pass by pass
    done = before >= 1 - eps                                    # halted before this pass
    last = torch.cat([done[:, 1:], ~done[:, -1:]], 1) & ~done   # the halting pass, or the cap
    weights = torch.where(last, 1 - before, scores.masked_fill(done, 0))
    return weights, (~done).to(scores.dtype).sum(1), (weights * last).sum(1)


def ponder_cost(steps, remainder):
    """Eq. 10: rho = N + R per position. `steps` carries no gradient (Eq. 14
    treats N as constant); the differentiable part is the remainder."""
    return steps + remainder


class UniversalACT(nn.Module):
    """UniversalGPT whose pass count every position decides for itself.

    forward() always unrolls all `max_steps` passes, which training needs;
    `dynamic=True` stops the loop once every position has halted. Later
    passes carry weight 0 for a halted position, so both give the same
    logits: the test suite pins this. eager PyTorch still applies the
    block to every position of the batch at each pass: halting early saves
    passes, not yet per-position work.

    Returns (logits, steps, remainder). `pos` swaps the learned position
    table for any module with the same contract (steps 04/12 use fixed
    sinusoids, which extend beyond the training length).
    """

    def __init__(self, vocab_size, max_steps, n_head, n_embd, block_size,
                 dropout=0.0, *, eps=0.01, halting_bias=-2.0, pos=None):
        super().__init__()
        self.core = UniversalGPT(vocab_size, max_steps, n_head, n_embd, block_size,
                                 dropout, step_encoding=False, max_steps=max_steps)
        if pos is not None:
            self.core.pos = pos
        self.halt = nn.Linear(n_embd, 1)            # W_h, b_h of Eq. 5
        nn.init.constant_(self.halt.bias, halting_bias)  # negative: start out pondering
        self.eps = eps

    def unroll(self, idx, dynamic=False):
        """States and halting signals of every pass: (B, steps, T, C), (B, steps, T)."""
        core = self.core
        h = core.tok(idx) + core.pos(torch.arange(idx.size(1), device=idx.device))
        states, signals = [], []
        for _ in range(core.n_steps):
            h = core.block(h)                       # the same weights at every pass
            states.append(h)
            signals.append(torch.sigmoid(self.halt(h)).squeeze(-1))
            if dynamic and (torch.stack(signals).sum(0) >= 1 - self.eps).all():
                break
        return torch.stack(states, 1), torch.stack(signals, 1)

    def forward(self, idx, dynamic=False):
        states, signals = self.unroll(idx, dynamic)
        weights, steps, remainder = halting_weights(signals, self.eps)
        out = (states * weights.unsqueeze(-1)).sum(1)      # Eq. 9
        return self.core.head(self.core.ln_f(out)), steps, remainder
