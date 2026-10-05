# Workflow — every change is a reviewed PR

This repo is built as an educational, paper-grounded reverse engineering.
**Nothing lands on `main` without a PR that a human reviewed.**

## Process per step

1. **Branch** from `main`: `step02-bigram`, `step03-attention`, …
   (or `chore/…` for non-code changes)
2. **Implement** in one standalone file, ≤ 100 substantive lines of code.
   If an educational step genuinely needs more, state and justify the exception
   in its PR.
3. **Update `PAPER_REVIEW.md`**: fill the step's review notes, tick the
   equations checklist, extend the mapping table with the PR link.
4. **Open a PR** using the PR template. The PR body *is* the human-readable
   explanation — a reader should understand the step from the PR alone,
   without reading the code.
5. **Add the step report** `reports/stepNN-<topic>.html`: a self-contained
   page (Mermaid diagrams, tables, charts, real run results) that shows
   what the step adds, how it differs from the previous step, what benefit
   it brings, and what the tests showed. The PR body is the prose; the
   report is the visual companion.
6. **Review**: a human reads the PR against the cited paper section
   ("does the code do what Eq. 1 actually says?"), runs the code, approves —
   or comments until it's right. The agent may also run an independent
   review pass.
7. **Merge** with squash. The squashed commit message = `stepNN: <topic>`.

## Structure: teaching files + a growing library

The end state is a coherent package, not a pile of loose scripts. Starting
with step 03, every code step ships **two versions of the same concept** in
one PR:

1. **`stepNN_topic.py`** — the standalone teaching file (≤ 100 LOC, runs by
   itself). It imports only shared **boilerplate** from `src/` (data
   loading, batching) and inlines the step's *new concept* — that inline
   copy is what the PR teaches. This is the textbook: read one file,
   understand one idea.
2. **`src/<module>.py`** — the canonical implementation of the same concept
   (e.g. `src/attention.py`, `src/tokenizer.py`), plus a test in `tests/`.
   This is the library the repo converges to.

The remaining duplication (concept code exists in the step file AND in
`src/`) is deliberate and accepted: the step file optimizes for readable
pedagogy, `src/` for being the real, assembled package. A **parity test**
per step pins the two copies together, so they cannot drift apart silently.
By step 12 the library is complete — nothing left to integrate at the end.

Rules that keep the two from drifting:

- Step files import only boilerplate from `src/` and inline their concept;
  the library imports only from `src/`.
- Every `src/` module gets a test in the same PR; every duplicated concept
  gets a parity test.
- Step 02 stays as-is (the bigram baseline has no reusable part).
- Every step ships its report under `reports/` (step 02's report was added
  retroactively to its PR).
- After step 12, one final refactor PR turns `src/` + `train.py` into the
  polished product and trims the step files to the pure teaching journey.

## Rules

- One step = one branch = one PR. No drive-by commits to `main`.
- Every step file runs standalone (no imports between steps).
- The 100-line limit protects readability; documented exceptions are allowed
  when they make an important concept clearer.
- Every PR answers: *what*, *why*, *grounded in which paper equation*.
- Deviations from the paper (e.g. pre-LN vs post-LN) are documented, never silent.

## Repo status

Private while under construction; written to be opened up later — that's why
docs are in English and self-contained.
