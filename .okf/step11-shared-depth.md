---
type: Architecture Decision
title: Step 11 — fixed-depth recurrence in classic GPT
description: Isolate shared computation across depth before introducing adaptive halting.
tags: [universal-transformer, weight-sharing, experiment-design]
status: draft
generated:
  by: openai/gpt-6.2-sol
  at: '2026-12-06T12:20:32Z'
sources:
  - id: ut
    title: Universal Transformers (arXiv v3 §2.1)
    resource: https://arxiv.org/html/1807.03819v3#S2.SS1
  - id: report
    title: Step 11 experiment report
    resource: ../reports/step11-universal.html
---

# Decision

Reuse one causal, pre-LN GPT block at every depth step. Learned token
positions enter once; one learned depth vector broadcasts before each call.
This borrows the paper's tied recurrence, not its post-LN encoder–decoder
or repeatedly added sinusoidal coordinates. Leave ACT for Step 12.[^ut]

# Comparison protocol

- Four independent blocks vs. four calls to a shared block at the same
  width (not the same parameter count). One independent narrow block
  exactly matches the four-call narrow no-step arm's parameter count.
- Four vs. eight calls with eight depth rows in both models: same stored
  parameter count, different number of rows used and different compute.
- Four shared calls with vs. without depth vectors; token positions remain.
- Match classic-4's size approximately with a wider block, then vary its
  pass count at a fixed budget without depth vectors. Compare the encoded
  and unencoded wide models at eight passes.
- Pair train windows within each seed and fix validation windows globally
  using separate CPU generators; global model RNG never chooses data.

See the report for the measured results, run command, and limits.[^report]

[^ut]: Universal Transformers (arXiv v3 §2.1).
[^report]: Step 11 experiment report.
