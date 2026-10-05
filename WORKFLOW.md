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
5. **Review**: a human reads the PR against the cited paper section
   ("does the code do what Eq. 1 actually says?"), runs the code, approves —
   or comments until it's right. The agent may also run an independent
   review pass.
6. **Merge** with squash. The squashed commit message = `stepNN: <topic>`.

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
