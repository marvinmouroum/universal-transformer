# Universal Transformer — from scratch

A Transformer reverse-engineered from the original papers — in small steps
(max. 100 lines of code per step), every step landed as a **reviewed PR**.

## The idea

Each step is **one standalone, runnable file**. You can read and execute every
file on its own — no import spaghetti between steps. We build against the
papers themselves:

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017)
2. [Universal Transformers](https://arxiv.org/abs/1807.03819) (Dehghani et al., 2018)

**[PAPER_REVIEW.md](PAPER_REVIEW.md)** is the living review journal: what each
paper section claims, how our code implements it, what we learned. It grows
with every PR.

## Steps

See [PLAN.md](PLAN.md) for the roadmap with learning goals and
[PAPER_REVIEW.md](PAPER_REVIEW.md) for the paper mapping.

| Step | Topic | Paper anchor |
|---|---|---|
| 02 | Bigram language model (the baseline) | — |
| 03 | Self-attention from scratch | Vaswani §3.2.1 |
| 04 | Multi-head attention + positional embeddings | Vaswani §3.2.2, §3.5 |
| 05 | Transformer block (LayerNorm, residuals, MLP) | Vaswani §3.1, §3.3 |
| 06 | Complete mini-GPT | Vaswani §3–4 |
| 07 | BPE tokenizer | Sennrich et al., 2016 |
| 08 | KV-cache | (engineering) |
| 09 | Encoder–decoder + cross-attention | Vaswani §3.1 |
| 10 | Modern Transformer variants: RoPE, RMSNorm, SwiGLU | Modern architecture references |
| 11 | Universal Transformer: shared recurrent block + time encoding | Universal Transformers (v3) §2.1 |
| 12 | Adaptive Computation Time and length generalization | Universal Transformers (v3) §2.2, §3.4; Graves 2016 (ACT) |

## How the repo converges

Each step exists twice, on purpose: as a **standalone teaching file**
(`stepNN_topic.py`, read one file, understand one idea — it imports only the
shared data boilerplate and inlines its new concept) and as a **reviewed
module in the library** (`src/<module>.py` + `tests/`, the real package).
Parity tests pin the two copies together so they cannot drift. Each step
also ships a **visual report** (`reports/stepNN-<topic>.html`):
diagrams, tables and the real training results, explained for humans.
By step 12 the library is complete; a final refactor PR leaves `src/` +
`train.py` as the coherent product. See [WORKFLOW.md](WORKFLOW.md).

```
stepNN_topic.py          # teaching journey: one runnable file per idea
src/                     # the assembled library (data, attention, …)
tests/                   # library tests + per-step parity tests
reports/                 # one self-contained HTML report per step
train.py                 # the product entry point (added later)
```

## Process

Every change goes through a PR that a human reviews and that is explained for
humans — see [WORKFLOW.md](WORKFLOW.md). The repo is private while under
construction; it is written to be opened up later.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch pytest
```

Run any step:

```bash
python step02_bigram.py
```

## Conventions

- Max. 100 lines of code per step
- Comments explain the *why*, not just the *what*
- No frameworks (no HuggingFace, no Lightning) — just PyTorch
