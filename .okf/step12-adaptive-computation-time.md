---
type: Architecture Decision
title: Step 12 — Adaptive Computation Time on the shared block
description: Each position learns how many passes of the shared block it needs; measured on copy and on an in-context lookup, each trained short and tested long.
tags: [universal-transformer, adaptive-computation-time, length-generalization, experiment-design]
status: draft
generated:
  by: bailian-cli/deepseek-v4.1-flash-1017
  at: '2026-12-06T19:54:00Z'
sources:
  - id: ut
    title: Universal Transformers (arXiv v3 §2.2, §3.4, Appendices B–C)
    resource: https://arxiv.org/html/1807.03819v3#S2.SS2
  - id: graves
    title: Adaptive Computation Time for Recurrent Neural Networks (Eqs. 5–13)
    resource: https://arxiv.org/abs/1603.08983
  - id: step11
    title: Step 11 — fixed-depth recurrence in classic GPT
    resource: /step11-shared-depth.md
  - id: report
    title: Step 12 experiment report
    resource: ../reports/step12-act.html
---

# Decision

Give every position of the Step 11 shared block a halting unit, following
Graves' equations: after each pass a position emits a halting signal, the
first pass whose running sum reaches 1 − ε is its last, that pass takes the
remainder as its weight, the output is the weighted mean of the passes, and
every position pays N + R in the loss with weight τ.[^graves] Universal
Transformers attach this unit to each position so that one weight set can
run for a data-dependent number of passes.[^ut] The build keeps the causal
pre-LN GPT block and adds fixed sinusoidal token positions without a depth
signal, building on the recurrence of Step 11.[^step11]

The paper's own reference listing differs from the equations it cites: it
reads the signal before each pass and blends passes geometrically. This step
implements the equations, not the listing.[^ut]

# Experiment protocol

- Two decoder-only tasks, each trained at length 5 and tested up to 60:
  - **Copy**, the paper's first algorithmic task: a random string, GO, the
    same string again.
  - **Lookup**: a shuffled dictionary of key–value pairs defining a random
    successor map, then GO and a walk that follows it.
- Every position with a successor is scored; there is no end-of-target marker.
- 16 symbols. Random even position offsets while training, as in the paper's
  algorithmic tasks; evaluation starts every row at position 0.
- Arms: an untied four-layer GPT, the shared block at two and at eight fixed
  passes, and dynamic halting with a cap of eight. 8,000 updates per arm and
  task, three seeds. Within a seed every arm sees the same batches and the
  same evaluation rows.
- Task accuracy and passes per position are reported separately.

# What pilot runs showed

Single short runs on one machine; each informed the protocol, none is a
general result.

- Copy is learnable at this scale once every copied position is scored. An
  earlier chained-lookup pilot had suggested otherwise; it had tested several
  hops inside one position, not copy.
- A chained lookup that needs several hops inside one position was not
  learned by any architecture at this scale, nor was a lookup scored once per
  example. Scoring every walk position fixed the second. The step therefore
  has no multi-hop task and makes no claim about depth that grows with input
  length.
- Without randomized offsets the untied model solved the lookup from absolute
  positions and collapsed on longer inputs.
- An end-of-walk target taught the training length: token accuracy at twice
  the training length fell from 0.99 to 0.44 in one run. That is why the
  lookup has none.
- Shared-weight arms converge more slowly than untied ones. Of 16, 32 and 64
  symbols, 16 was the only alphabet at which every arm converged within the
  teaching budget.

Measured results, the run command and the limits of the comparison are in
the report.[^report]

[^graves]: Graves (2016), Eqs. 5–13.
[^ut]: Universal Transformers, arXiv v3 §2.2, §3.4 and Appendices B–C.
[^step11]: Step 11 decision card.
[^report]: Step 12 experiment report.
