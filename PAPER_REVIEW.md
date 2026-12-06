# Paper Review — the journal behind the code

This repo reverse-engineers the Transformer from two papers. Every PR that adds
code **must** update this document: what the paper section says, how we
implemented it, and what surprised us. The result is a paper review written in
executable form.

## The papers

1. **[Attention Is All You Need](https://arxiv.org/abs/1706.03762)** — Vaswani et al., 2017.
   The foundation. Introduces the Transformer: scaled dot-product attention,
   multi-head attention, the encoder–decoder stack, positional encodings.
2. **[Universal Transformers](https://arxiv.org/abs/1807.03819)** — Dehghani et al., 2018.
   The "universal" upgrade: shared weights across depth (parallel over
   positions), optional Adaptive Computation Time (ACT), and a universality
   argument under specific assumptions (v3 §4 and Appendix B).

Our build path is decoder-first (GPT-style), then widens to the full
encoder–decoder. Step 10 is an explicitly paper-external excursion into later
architecture variants; steps 11–12 implement the Universal Transformer ideas.

## Mapping: paper → code

| Paper (§) | Concept | Our step | PR |
|---|---|---|---|
| — | Baseline: what a language model is without attention | 02 Bigram | [#2](https://github.com/marvinmouroum/universal-transformer/pull/2) |
| 3.2.1 | Scaled dot-product attention (Eq. 1) | 03 Attention | [#4](https://github.com/marvinmouroum/universal-transformer/pull/4) |
| 3.2.2 | Multi-head attention (Eqs. 2–4) | 04 Multi-head | [#7](https://github.com/marvinmouroum/universal-transformer/pull/7) |
| 3.5 | Positional encodings (Eq. 5) | 04 Multi-head | [#7](https://github.com/marvinmouroum/universal-transformer/pull/7) |
| 3.1, 3.3 | Block: residuals, LayerNorm, position-wise FFN | 05 Block | [#8](https://github.com/marvinmouroum/universal-transformer/pull/8) |
| 3.1, 4.x | Full stack, training recipe (Eqs. 6–7, label smoothing) | 06 Mini-GPT | [#9](https://github.com/marvinmouroum/universal-transformer/pull/9) |
| — | (Not in the papers: byte-pair encoding, see Sennrich 2016) | 07 BPE | [#10](https://github.com/marvinmouroum/universal-transformer/pull/10) |
| — | (Engineering, not in papers: KV-cache) | 08 KV-cache | [#11](https://github.com/marvinmouroum/universal-transformer/pull/11) |
| 3.1, 3.2.3 | Encoder self-attn + decoder cross-attn + masks | 09 Enc-Dec | — |
| — | Later variants: RoPE, RMSNorm, SwiGLU (not in either paper) | 10 Modern variants | [#13](https://github.com/marvinmouroum/universal-transformer/pull/13) |
| UT v3 §2.1, Eqs. 4–7 | Shared weights across depth; position/time signal (adapted) | 11 Universal Transformer | [#14](https://github.com/marvinmouroum/universal-transformer/pull/14) |
| UT v3 §2.2, Appendix C | Adaptive Computation Time | 12 ACT | [#15](https://github.com/marvinmouroum/universal-transformer/pull/15) |
| UT v3 §§3.4, 4, Appendix B | Algorithmic length generalization; universality argument | 12 ACT experiment | [#15](https://github.com/marvinmouroum/universal-transformer/pull/15) |

## Review notes (filled per step)

### Step 02 — Bigram baseline
_Why start here:_ A language model is a function `P(next | context)`. A bigram
model reads exactly **one preceding token** — it is a deliberately weak
baseline that later architectures should beat with lower perplexity.

_Findings after implementation (run `python step02_bigram.py`):_
- The whole model is one `nn.Embedding(65, 65)`: row *i* holds the logit
  distribution for "which character follows character *i*". No context axis
  is used — input shape `(B, 1)` is the entire "context window".
- Untrained, the model scores worse than chance (loss 4.74 vs the uniform
  guess `ln(65) ≈ 4.17`): random embedding rows are not yet a distribution.
- After 3000 AdamW steps: val loss **2.47 → perplexity ≈ 11.8**. This is the
  **baseline number** every later step is measured against.
- Samples are character-frequency gibberish with word-ish shapes
  ("Whaight theriou momaren") — plausible letter pairs, no words. All structure
  a bigram model can ever capture is one step of transition statistics.

### Step 03 — Scaled dot-product attention
_Paper says (§3.2.1, Eq. 1):_ `Attention(Q,K,V) = softmax(QKᵀ/√d_k)·V`.
_Findings after implementation (run `python step03_attention.py`):_
- **Why 1/√d_k:** with raw dot products the score variance grows with d_k;
  softmax then saturates to near one-hot vectors and gradients vanish. Our
  test `test_scores_are_scaled_by_sqrt_d_k` shows unscaled scores exceeding
  the scaled range by an order of magnitude at d_k = 512.
- **Mask before softmax, not after:** masked positions must receive -inf
  scores so their softmax probability is *exactly* 0. `test_first_position_
  can_only_see_itself` and `test_identical_tokens_attend_uniformly` verify
  the resulting weight structure.
- **Deviation (documented):** no positional encodings yet — step 04 adds
  learned positions. Even so, the causal mask leaks *some* position
  information (position i can see exactly i-1 tokens).
- **Honest result:** single-head attention (d_head 32, block 16, 3000 steps)
  reaches val ppl **11.9 — it matches but does not beat the bigram baseline
  (11.8)**. Attention alone is not a free win: without positional encodings,
  multiple heads, an MLP and depth, the mechanism has little to exploit.
  Steps 04–06 add exactly those and are expected to unlock the gain.

### Step 04 — Multi-head attention
_Paper says (§3.2.2):_ project Q, K, V into h smaller subspaces, attend in
each, concat. "Multi-head attention allows the model to jointly attend to
information from different representation subspaces at different positions."
_Positional encodings (§3.5):_ attention itself is permutation-invariant —
order must be injected. The paper uses fixed sinusoids; GPT uses learned
vectors. We compare both.

_Findings after implementation (run `python step04_multihead.py`; ablation
matrix in `reports/step04-multihead.html`, 3000 steps, eval = 20×512 val
batches, seed 1337):_
- **Heads are free.** Splitting 32 dims into 4 heads × d_head 8 keeps the
  parameter count identical to one full-width head (8,353 either way) —
  heads *partition* the width instead of adding to it. That is exactly the
  paper's claim that the total cost "is the same as ... single-head
  attention with full dimensionality". The only new parameters are W^O
  (Eq. 2), which lets heads combine their findings.
- **Positions carry this step.** Learned positions alone (1 head):
  val ppl 11.00 → 9.83. Attention is a weighted average over a *set* —
  without PE the model cannot know WHICH earlier char is which distance
  away. This was step 03's documented gap, and it was the bigger one.
- **Heads and positions interact.** 4 heads bought 0.28 ppl without
  positions (11.00 → 10.68) but 0.64 with them (9.83 → 9.19): heads can
  only specialize if the model can tell positions apart.
- **Learned ≈ sinusoidal here:** 9.19 vs 9.26. The paper's fixed Eq. 5
  costs nothing measurable at block size 16 — and saves the 512-parameter
  position table. GPT's learned choice is a scaling-era preference, not a
  small-data winner.
- **Residual earns its place already:** removing `x + attn(x)` costs
  9.19 → 9.65. The raw signal must survive the attention rewrite.
- **Honest result: first step to beat the baseline** — val ppl **9.19 vs
  bigram 11.8 (−22%)** and step 03's 11.9. Samples gain Shakespeare's
  *shape*: dialogue headers ("DUTENTENTA:"), real word boundaries — but
  sentences are still nonsense. No MLP, no LayerNorm, depth 1 yet.
- **Deviation (documented):** this is attention + residual only, NOT the
  paper's full block (no FFN §3.3, no LayerNorm) — those arrive in step 05,
  deliberately one concept per step.

### Step 05 — The block
_Paper says (§3.1, §3.3):_ each layer = attention + position-wise FFN, each
wrapped in residual connection + layer norm. The paper uses **post-LN**:
`LayerNorm(x + Sublayer(x))`. We follow GPT's **pre-LN** form,
`x + Sublayer(LayerNorm(x))`, and record the difference here.

_Findings after implementation (run `python step05_block.py`; ablation matrix
in `reports/step05-block.html`, 3000 steps, eval = 20×512 val batches, seed
1337):_
- **The MLP is the bigger half of the block.** Adding the 4×-expanded GELU
  MLP to step 04's model (no LayerNorms yet): val ppl 9.19 → 8.41. Attention
  moves information *between* positions; the MLP is where each position
  *processes* what it gathered — a per-token two-layer network.
- **LayerNorm helps, mildly, at this scale:** 8.41 → 8.15 (one block).
- **Stacking works out of the box — that's the pre-LN promise.** 1 → 2 → 3
  blocks: 8.15 → 7.52 → 7.33 at a constant lr of 1e-3 with no warmup. The
  residual stream stays clean and every additional block is a strict
  refinement.
- **Post-LN vs pre-LN, honestly:** at depth 2 post-LN (the paper's 2017
  form) trains fine here and lands at 7.65 vs 7.52 — no divergence at all.
  The famous pre-LN stability advantage is a *deep-stack* phenomenon (the
  paper itself needed a warmup schedule, Eq. 6, for its 6+ layer stacks);
  at our depth both forms work, pre-LN slightly better.
- **Dropout 0.1 did nothing:** 7.52 with and without. Train ≈ val throughout
  — at 65-char vocab, block 16 and 3000 steps there is no overfitting to
  suppress. Kept at 0.1 in the teaching file because it is the standard
  recipe, documented here as a no-op at this scale.
- **Honest result: first clear win over the baseline with margin** — val ppl
  **7.52 vs bigram 11.8 (−36%)**. Samples now have real dialogue headers
  ("COLIZARM:", "JUS:"), mostly-English words and plausible punctuation;
  sentences still drift into nonsense, which is step 06's job (context 256,
  full recipe).
- **Deviation (documented):** step 05 starts importing the previously taught
  canonical module (`src/multihead.py`) as boilerplate instead of re-inlining
  attention — otherwise no step file could stay ≤ 100 LOC from here on, and
  step 06 (full GPT) would be impossible. The concept itself was pinned by
  step 04's parity test.

### Step 06 — Mini-GPT
_Paper says (§3.1):_ the decoder stack — token + positional embeddings,
N × (attention + FFN) blocks, final linear layer; trained on next-token
prediction. The original recipe (§5.3) adds Adam **warmup (Eq. 6)** and
**label smoothing (Eq. 7)** — see deviations below.

_Findings after implementation (run `python step06_gpt.py`; 3000 steps,
eval = 20×512 val batches, seed 1337):_
- **Scale unlocks the mechanism.** block 16 → 256, width 32 → 128,
  depth 2 → 4: val ppl **7.52 → 4.72** (841k params) — −37% vs step 05,
  **−60% vs the bigram baseline (11.8)**. Four things changed at once and
  were *not* individually ablated here — steps 04/05 already isolated
  positions, heads, MLP and depth; this step buys context, width and
  depth together, which is exactly what a GPT config is.
- **Sinusoidal wins again — and for free.** Eq. 5 PE beats learned
  positions at full scale: 4.63 vs 4.72, while *deleting* the 32,768-
  parameter position table (808,513 params total). Same ranking as step
  04 (9.26 vs 9.19, closer there): the paper's fixed sinusoids are not a
  compromise, at this scale they are the better deal.
- **Sampling knobs are visible in the raw text.** Same trained model,
  same seed position, 400 chars each: `T=1.5, no top-k` produces word
  salad with English-shaped pseudo-words ("'sizarns", "Horth!");
  `T=0.7, top-k 40` gives the cleanest sample — real speaker headers
  (MENENIUS, PAULINA), verse rhythm, near-grammatical lines. Temperature
  reshapes the whole distribution, top-k only amputates its tail; they
  compose.
- **Deviation (documented):** no warmup schedule (Eq. 6) and no label
  smoothing (Eq. 7) — plain AdamW at constant lr 1e-3. Pre-LN is why
  this trains without warmup at depth 4 (step 05's finding); at this
  scale label smoothing measurably hurts small-vocab LMs. The paper's
  400k-step warmup exists for its post-LN 6-layer stack, not for ours.
- **Structural lesson:** the learned PE table caps `forward()` at
  block_size tokens — `generate()` must crop every step. That fixed-size
  attention window over the whole past is exactly the O(n²) cost step
  08's KV-cache attacks.

### Step 07 — BPE tokenizer
_Scope:_ byte-pair encoding is **not in either paper under review** — it is
Sennrich et al. 2016 (`arxiv:abs/1508.07909`), the basis of GPT-2's
tokenizer. This step builds the engineering layer that decides what a
"token" even is: the paper models consume whatever `src/tokenizer.py`
hands them.

_Findings after implementation (run `python step07_bpe.py`; 3000 steps,
eval = 20×512 val batches, seed 1337, vocab 256 = 65 chars + 191 merges):_
- **The merges read like English.** Learned in 23 s from the raw corpus:
  `'e '`, `'th'`, `'t '`, `'s '`, `'ou'`, `'er'`, … then multi-char units
  (`' o'`, `':\n'`). No syllable rules are programmed in — pure pair
  frequency statistics produce them, which is the Sennrich insight.
- **Compression at vocab 256 is modest: 1.85 chars/token** — the same
  block_size 256 attention window now covers ~473 characters (+85% vs the
  char model) for 890k params (+6% vs step 06's 841k; the bigger vocab
  grows both the embedding table and the head).
- **Honest result: a per-character tie.** Token ppl 18.42 normalizes to
  **char-ppl 4.85** vs step 06's 4.72 (2.913 nats/token ÷ 1.85 = 1.574
  nats/char vs 1.552). Within init noise (±0.2). BPE at this scale buys
  *context per window*, not better next-character prediction — the raw
  cross-entropy comparison across vocabularies (2.913 vs 1.552 "looks
  worse") would be exactly the misleading number this metric exists to
  prevent.
- **Samples keep the dialogue format** (DUKE VINCENTIO, TRANIO, JULIET
  headers, Q&A structure) and now cover ~740 chars per 400-token sample;
  verse rhythm is slightly weaker than step 06's — fewer, harder
  decisions per character at equal training steps.
- **Structural note:** `src/data.py` gained a tokenizer-agnostic
  `TokenData` base (split + batching over any pre-encoded id stream);
  `CharData` is now the character-level special case, unchanged API.
  `TokenData.batch` also rejects sources shorter than block_size with a
  clear error instead of torch's cryptic randint failure.
- **Corpus caching:** `load_text` now caches Tiny Shakespeare under
  `data/` (gitignored) — one good connection keeps every later run
  offline-capable. Found the hard way on a boat hotspot.
- **Deviation (documented):** char-seeded, not byte-seeded BPE — GPT-2's
  byte-level base alphabet (256) exists so any UTF-8 string encodes;
  ours raises KeyError outside the training alphabet instead. A teaching
  simplification, pinned by `test_encode_is_alphabet_bound`.

### Step 08 — KV-cache
_Scope:_ caching is **engineering, not in either paper** — the papers never
say generation must recompute. Step 08 attacks the O(n²) in decoding.

_Findings after implementation (run `python step08_kv_cache.py`; untrained
4×128 model, seed 1337 — correctness and timing are weight-independent):_
- **The quadratic is real and visible in one number:** 400 tokens cost
  69,760 token-forwards with full recompute (`sum(min(i, 256))`) vs
  **400 with the cache — 174× less work**. Producing token n re-runs the
  stack over all n tokens and throws away every K/V it just computed.
- **Correctness is exact, with a documented boundary:** same seed ⇒ the
  cached path samples the *identical* 200 tokens as full recompute
  (`test_cached_generation_matches_full_within_the_window`). The split
  point is principled: once the 256-window slides, full recompute
  renumbers positions 0..255 while the cache keeps each token's original
  positional embedding — same information, different bookkeeping.
- **A test-found bug worth naming:** the first draft re-processed the
  prompt's last token after prefill (positions shifted, duplicate K/V).
  Parity caught it immediately — prefill's own logits must produce the
  first sampled token. Also found: eviction must slice to block_size,
  not drop one row, or multi-token appends overshoot the window.
- **Wall-clock is honest work, backend-dependent** (400 tokens, block
  256, PyTorch eager):
  - **CPU: cache wins everywhere** — 4.8× at 0.8M params, 7.1× at 25M,
    7.6× at 85M, 9.4× at block 1024 (476→2369 tok/s at 0.8M).
  - **MPS: cache loses below ~85M params** (0.7× at 0.8M and 25M, 1.2×
    at 85M) — eager-mode kernel-launch overhead per tiny step dominates
    until matmuls do. The teaching file prints both backends so nobody
    reads the MPS row as "the cache is pointless".
  - Production stacks (CUDA graphs, compiled kernels, batched serving)
    amortize exactly the overhead that hides the arithmetic win here.
- **Implementation shape:** `src/multihead.py` gained an optional
  `(cache, layer_idx)` pair — cached steps need no causal mask because
  the cache ends in the present; `src/block.py`/`src/gpt.py` pass it
  through; the no-cache path is byte-identical to step 07 (pinned).
  `src/kv_cache.py` = `KVCache` + `generate_cached` with the same
  contract as `GPT.generate`.

### Step 09 — Encoder–decoder + cross-attention
_Paper says (§3.1, §3.2.3):_ the 2017 Transformer is a seq2seq machine. The
encoder stack reads the source with plain **bidirectional** self-attention —
a source is fully given, there is no future to hide. The decoder stack writes
the target with **masked** self-attention (§3.2.3's causal mask) plus a third
sublayer, "encoder-decoder attention": "the queries come from the previous
decoder layer, and the memory keys and values come from the output of the
encoder. This allows every position in the decoder to attend over all
positions in the input sequence." And because batches are padded, every
attention layer must "employ zero attention over padding" — pad keys at
softmax weight exactly 0.

_Findings after implementation (run `python step09_encoder_decoder.py`; task:
sort ≤ 8 random digits, 2000 steps, 2+2 layers × 2 heads × 64 emb, seed 1337,
~16 s on mps; review re-runs landed at 99.0–99.8% seq acc — mps kernels are
not run-to-run deterministic, the band is "task solved"):_
- **Cross-attention is the one thing self-attention cannot fake.** Self-
  attention only ever mixes positions of ONE sequence with itself; bridging
  two is a structural change, not a data trick. The decoder layer grows from
  two to three residual sublayers (self-attn, cross-attn, MLP) — exactly
  §3.1's decoder diagram, and the same `scaled_dot_product_attention` kernel
  from step 03 serves all of it.
- **Result: the task is learned essentially perfectly.** Val sequence acc
  **99.8%**, val token acc **99.9%** (512 held-out rows, greedy decoding),
  train loss **2.680 → ~0.000** over 2000 AdamW steps at **235,149 params**.
  The independent review pass re-verified the five paper-critical properties
  from scratch — encoder bidirectional under source perturbation, decoder
  causal under future perturbation, cross-attention Q from the decoder
  stream and K/V from the memory, pad keys at softmax weight *exactly 0.0*,
  scores scaled by 1/√d_head — all hold; `pytest tests/` is 85/85.
- **The mask zoo, concretely:** encoder self-attention sees ONLY the padding
  mask (bidirectional); decoder self-attention is `causal | target-padding`;
  cross-attention sees only source padding (no triangle — the whole source is
  "past"); the loss adds `ignore_index=PAD`. Each mask is guarded by a
  tamper test that proves junk at pad slots cannot change real outputs.
- **What masks get wrong, silently — three bugs the tests caught before they
  could ship:** (1) the fused K/V projection was chunked on the wrong dim,
  handing every head half-dims of both k and v — outputs stayed plausible,
  only the parity test failed; (2) targets were sorted from UNMASKED rows,
  sorting PAD into the digits — it only works because the specials are
  numbered last (PAD = 12 > digits 0–9), so pads park at the tail of the
  sort; (3) the EOS scatter index equals the row length, which for
  full-length rows is the tensor edge — the extra pad column must exist
  before scattering. None of the three crashed loudly: masks are exactly the
  kind of code whose failures look like training noise, and every one was
  caught by a property/parity test instead of an exception.
- **Deviation (documented):** greedy argmax decoding instead of the paper's
  beam search (§5.3, beam 4 + length penalty) — teaching scale; the parity
  test pins the decode loop identical in both copies. Pre-LN instead of 2017
  post-LN is the repo-wide choice (step 05). One shared token table for both
  stacks (§3.4 explicitly suggests sharing); the output head stays separate.
  No warmup (Eq. 6), per step 06's finding. And the decoder re-runs its
  whole stack per generated token — step 08's KV-cache is the known fix,
  deliberately not wired here to keep the new concept isolated.

### Step 10 — Modern architecture variants
_Scope:_ RoPE, RMSNorm and SwiGLU are later design choices, not claims made by
either paper in this review. This step compares them honestly as a separate
engineering excursion.

_Findings after implementation (run `python step10_modern.py`; Tiny
Shakespeare, both arms 4 layers × 4 heads × 128 emb, block 256, batch 64,
3000 AdamW steps, seed 1337, char-level, one run per arm on mps):_
- **Honest result: one run per arm, 0.11 ppl apart, no error bar.** Classic
  2017 val loss **1.531 (ppl 4.62, 841,281 params)**; modern (RoPE + RMSNorm
  + SwiGLU) val loss **1.554 (ppl 4.73, 804,289 params)** — modern 2.4%
  behind. That gap does not rank the two stacks: the classic arm alone scored
  **4.72** in step 06 with the same configuration and seed, so two runs of
  the *same* model differ by as much as the two arms do here. Several seeds
  per arm were not run; speed, memory and longer contexts were not measured.
  What the run does show: the modern stack trains and lands within 2.4% of
  the classic perplexity with 4.4% fewer parameters.
- **Same seed is not the same batches.** Batching (`randint` on the device)
  and dropout both draw from the device generator, and the two architectures
  draw different numbers of dropout values — the two arms see different
  batch sequences from the second step on (checked over 20 steps on mps and
  cpu; with dropout off the sequences are identical). Data order is
  therefore an uncontrolled part of the comparison; a dedicated generator
  for batching would fix it.
- **Where the 36,992-parameter gap comes from:** all three swaps make the
  modern model smaller — no position table (−32,768), FFN 768 smaller per
  block after `int()` rounding of 8/3 and no biases (−3,072), norms without
  bias (−1,152).
- **Position moved from the embedding into the attention.** Classic adds a
  learned position vector to each token (step 04/06); the modern arm has
  *no* positional embedding module at all — `RoPE` rotates each head's Q/K
  by an angle growing with the position index, so a score q_m·k_n depends
  only on the offset m−n. Pinned by test: shifting both positions by the
  same amount leaves the score unchanged (translation equivariance), and
  position 0 is the identity rotation. **This does not extend the context:**
  the cos/sin table is sized to `block_size`, so the modern model fails at
  257 tokens exactly like the classic one. Running RoPE past its trained
  length needs angle-scaling methods (position interpolation, NTK-style
  scaling) and usually fine-tuning — literature, not implemented here.
- **RMSNorm = LayerNorm minus mean-centering.** One line
  (`x/RMS(x) · g`), no bias, half the statistics — pinned to the manual
  formula, scale-invariant like LayerNorm.
- **SwiGLU = gated FFN, param-matched.** Three matrices
  `(silu(xW_gate) ⊙ xW_up)W_down`; at inner width 8/3× the parameter count
  comes within 1% of the classic 4× FFN (3·n·(8/3)n ≈ 2·n·4n = 2n²),
  pinned in `tests/test_swiglu.py`. The gate test proves the point of
  gating: zero the gate projection and the whole MLP output collapses to
  exactly 0 — the value path is blocked, not scaled.
- **Implementation shape:** three composable modules (`src/rope.py`,
  `src/rmsnorm.py`, `src/swiglu.py`) + thin assembly
  (`src/modern_gpt.py`); classic `Block`/`GPT` untouched (steps 05–09 and
  their tests byte-identical). Teaching file inlines the modern stack and
  imports the classic arm from `src.gpt` — the A/B is one script, one
  seed, one dataset. Parity test pins teaching copy ≡ library copy.
  `step10_modern.py` is 102 substantive lines (151 with docstring, comments
  and blanks) — two over the 100-line budget; the same count puts step 09
  at 122.

### Step 11 — Universal Transformers, shared weights
_Paper says ([arXiv v3 §2.1](https://arxiv.org/html/1807.03819v3#S2.SS1)):_
recur over refinements of the whole sequence, not over tokens. Each call
shares both attention and transition weights. Eqs. 1–3 define attention;
Eqs. 4–5 specify a refinement with post-LN and coordinate signal `Pᵗ`;
Eqs. 6–7 define `Pᵗ` as the sum of fixed sinusoidal position and depth vectors,
added at **every** refinement. The paper's encoder attends bidirectionally;
its causal decoder also cross-attends to the encoder.

_Adaptation:_ we keep the classic GPT's causal pre-LN block, GELU MLP (not
the paper's ReLU feed-forward or separable convolution), final LayerNorm,
and decoder-only next-character head. Initialize `H⁰ = token + learned position`
once, then use `Hᵗ = Block(Hᵗ⁻¹ + Eₜ)`, broadcasting one learned depth
vector across all positions. The no-step arm omits `Eₜ`; it still has learned
token positions. This is fixed-depth Tiny Shakespeare, not the paper's
encoder–decoder or a reproduction of LAMBADA. No ACT or universality test.

_Design and checks:_ at width 128, classic-4 and the four-pass shared arms
match depth, not parameter count. Classic-1 exactly matches the narrow
no-step arm's count. The narrow encoded arms each allocate 8 × 128 depth
parameters; the four-pass arm never reads rows 5–8 (zero task gradient there;
AdamW may still decay the weights). At width 248 and eight heads, the wide
arms nearly match classic-4's parameter count. The wide sweep changes only
pass count (1, 2, 4, 8), without depth vectors; a fifth wide arm adds depth
vectors at eight passes. One wide pass without depth vectors is a one-block
GPT. Reuse starts with one block object, not copies initialized alike.
Tests pin fixed parameter counts across depths, block reuse, row gradients,
causality, one-pass GPT equivalence, and teaching/library parity. The actual
training path is tested with recorded batches: separate CPU generators pair
training windows within each seed and validation windows across all arms and
seeds, regardless of how much dropout RNG the models consume.

_Findings:_ one run on char Tiny Shakespeare covered every arm at 600 AdamW
updates per seed (batch 8, context 256, seeds 1337–1339; 1/40 of the training
characters processed per arm in Steps 06/10). Mean validation perplexity ±
sample SD, by comparison:

- **Narrow:** classic-4 **10.266 ± 0.131** (841,281 params); classic-1
  **11.882 ± 0.065** (247,617); shared-4+step **11.590 ± 0.078** (248,641);
  shared-8+step **11.075 ± 0.317** (248,641); shared-4 without depth vectors
  **11.195 ± 0.177** (247,617). Classic-4 beat every narrow shared arm at
  each seed. At the exact same parameter count, shared-4 beat classic-1
  at each seed but took longer.
- **Wide:** with 836,817 params, one, two, four and eight unencoded passes
  gave **9.956 ± 0.354**, **10.052 ± 0.203**, **9.321 ± 0.073**, and
  **8.845 ± 0.107** respectively. Four beat both one and two, and eight
  beat four, at every seed; one versus two changed order. Eight encoded
  passes gave **9.052 ± 0.020** (838,801 params), behind wide-8 without
  encoding at every seed. All three four- and eight-pass wide arms scored
  below classic-4 at every seed, but took longer.

These are short equal-update, equal-token runs, not an equal-compute benchmark
or a general ranking. The full command took 24 min 19.94 s on Apple M4 /
PyTorch 2.14.1 (MPS). Exact per-seed losses, perplexities, timings and
commands are in the [Step 11 report](reports/step11-universal.html).

### Step 12 — Adaptive Computation Time
_Paper says ([UT v3 §2.2](https://arxiv.org/html/1807.03819v3#S2.SS2)):_ ACT "is a
mechanism for dynamically modulating the number of computational steps needed
to process each input symbol (called the 'ponder time')". The UT adds "a
dynamic ACT halting mechanism to each position", and "[o]nce the per-symbol
recurrent block halts, its state is simply copied to the next step until all
blocks halt, or we reach a maximum number of steps." The paper defers to
Graves (2016) for the mechanism and prints its own TensorFlow variant in
[Appendix C](https://arxiv.org/html/1807.03819v3#A3).
[§3.4](https://arxiv.org/html/1807.03819v3#S3.SS4) trains Copy, Reverse and
Addition at sequence length 40 and evaluates at 400, with "positions starting
with randomized offsets to further encourage the model to learn
position-relative transformations". [Appendix B](https://arxiv.org/html/1807.03819v3#A2)
argues that a Transformer of constant depth cannot run functions whose
sequential steps grow with the input, while a UT can if its number of steps
does, "independently of whether or not adaptive computation time is employed".

_Graves (2016), [Eqs. 5–13](https://arxiv.org/abs/1603.08983):_ `hⁿ = σ(W_h sⁿ + b_h)`;
a position stops at the first `n` whose running sum reaches `1 − ε`, capped at
`M`; the remainder `R = 1 − Σ₍ₙ<N₎ hⁿ` is the last weight; the output is the
weighted mean `Σ pⁿ sⁿ`; every position pays the ponder cost `N + R`, added
to the loss with weight `τ`.

_Adaptation:_ we keep the causal pre-LN GPT block of Step 11, switch to fixed
sinusoidal token positions (a learned table has no rows beyond the training
length) and add no depth signal. Each position's halting unit reads its state
after each pass. We follow Graves' equations, not the paper's Appendix C
listing, which reads the signal before each pass and blends passes
geometrically (`w · new + (1 − w) · previous`). `ε` is 0.01, as in Graves'
experiments; the UT paper states no value;
the cap is 8; `τ` is 0.01; the halting bias starts at −2, so positions begin
near the cap. Graves starts at +1 to avoid long pondering early in training
and calls the choice of `τ` a weakness of the method; we did not tune it. The
ponder cost is averaged over positions with the mean-reduced cross-entropy
(Graves sums it over the sequence). Training always unrolls all eight passes;
at inference the loop can stop once every position has halted, with the same
logits (pinned by a test).

_Design and checks:_ two decoder-only tasks, each trained at length 5 with 16
symbols and tested up to 60: **Copy** (a random string, GO, the same string:
the paper's first algorithmic task) and a **lookup** (a shuffled key–value
dictionary, GO, a walk that follows it). Every position with a successor is
scored. Training rows start at a random even position below 96; evaluation
starts at position 0. Four arms per task: `classic-4` (untied GPT),
`shared-2` and `shared-8` (Step 11's block at two and eight fixed passes) and
`act-8` (halting, cap 8). One block has 52,371 parameters, the halting unit
adds 65, `classic-4` has 201,747. Each arm gets 8,000 AdamW updates per task
(batch 64, lr 1e-3), seeds 1337–1339; within a seed every arm sees the same
batches, and every arm and seed is scored on the same 1,024 rows per test
size. Token accuracy is teacher-forced; sequence accuracy is the exact greedy
continuation; passes per position are reported separately. Tests compare the
halting weights with a hand-written loop over Eqs. 6–8 and 13, pin the ponder
gradient (Eq. 14), show that halting at once reproduces the one-pass model and
that early stopping matches the full unroll, that the time penalty alone
shortens pondering, and that teaching copy and library agree in values and
gradients.

_Findings (one run per arm, task and seed on Apple M4 / PyTorch 2.14.1 (MPS);
means ± sample SD over three seeds):_
- **Halting settles on a depth for each task, not always the same one.** With
  eight passes available, `act-8` used 1.95 passes per position on the lookup
  (7% of positions after one pass, 90% after two) and 1.95–1.99 at every test
  size; `shared-2` solves the lookup with two. On copy it found different
  depths in different seeds: 1.88 and 1.85 passes in seeds 1338 and 1339, with
  exactly 2.00 on the positions that have a target, and 3.18 in seed 1337
  (4.31 on scored positions, 2.24 on the others).
- **Lookup: every arm generalizes in length.** Token accuracy at the training
  size: `classic-4` **0.9984 ± 0.0016**, `shared-2` **0.9925 ± 0.0074**,
  `shared-8` **0.9916 ± 0.0078**, `act-8` **0.9901 ± 0.0073**. At 16 pairs and
  walk 60 (a 94-token row against 17 in training): **0.9788 ± 0.0098**,
  **0.9684 ± 0.0067**, **0.9779 ± 0.0045**, **0.9575 ± 0.0083**. The mean for
  `act-8` stayed within 0.033 of the best arm at every size; per seed it was
  higher in 3 of 45 comparisons and lower by at most 0.058. It had not
  converged in seed 1339 (0.982 on training-length rows at the end, against
  0.993 and 0.998). Sequence accuracy on the 60-step continuation was 0.36–0.54.
- **Copy: learned, not generalized.** Every arm copied the training length (at
  least 0.999) and no arm produced an exact longer row except one. Token
  accuracy at length 8: `classic-4` **0.072 ± 0.006**, `shared-2`
  **0.064 ± 0.001**, `shared-8` **0.141 ± 0.083**, `act-8` **0.322 ± 0.444**,
  the last resting on seed 1337 (0.83 against 0.07 in the other two). Beyond
  length 8, token accuracy is not monotone: it reaches 0.41 for `shared-8` at
  length 12 as the model repeats plausible symbols, then falls to 0.067–0.080
  at length 60, the level of always repeating the previous symbol (1/16).
  Sequence accuracy is zero from length 8 in every run except seed 1337's
  `act-8` (0.19). The paper reports the same collapse for its Transformer on
  copy (0.53 character and 0.03 sequence accuracy) but 0.91 and 0.35 for its
  Universal Transformer; ours did not reproduce that advantage.
- **Halting reacts to the input, usefully or not.** In the one `act-8` seed
  that pondered longer on copy, mean passes rose from 3.18 at the training
  length to 4.00 at length 12 and fell back to 3.30 at length 60; that run is
  also the only one that copied a longer string at all (0.83 token accuracy,
  0.19 exact rows at length 8). In the other seeds passes stayed within
  1.76–1.89 at every length and copied nothing. One seed of three is an
  observation. We did not analyse what that model computes on strings it
  cannot copy, so nothing here tests Appendix B.
- **Shared weights converge more slowly.** At 2,000 updates on the lookup:
  `classic-4` 0.938, `shared-8` 0.746, `act-8` 0.784; by 8,000 every arm is
  above 0.98. The comparison matches updates, not compute: `shared-8` and
  `act-8` unroll eight passes per update, and no wall-clock saving from
  halting was measured.
- **What pilots changed:** with the lookup trained at position 0 only,
  `classic-4` reached 100% on the training length and 14% on the longest
  inputs (64 symbols, 8,000 updates); with randomized offsets, 37% (12,000
  updates). Scoring EOS after the walk cost about half the token accuracy at
  twice the training length (0.99 against 0.44), so neither task has an end
  marker. A chained lookup needing several hops inside one position was not
  learned by any arm at this scale, nor a lookup scored once per example.
  With 32 or 64 symbols the shared arms were still at 90–93% when 8,000
  updates ended. Each is one pilot run on one seed.

These are short equal-update runs of two toy tasks: not a ranking of
architectures and not evidence about ACT on real data. Exact per-seed numbers,
pass counts and learning curves are in the [Step 12 report](reports/step12-act.html).
Training the four arms on both tasks took 40 min 20 s per seed on average
(sum of the reported train times).

## Equations checklist

- [x] Eq. 1 (Vaswani): scaled dot-product attention
- [x] Eqs. 2–4 (Vaswani): multi-head attention
- [x] Eq. 5 (Vaswani): sinusoidal positional encoding
- [ ] Eq. 6 (Vaswani): Adam warmup schedule
      (`d_model^-0.5 · min(step^-0.5, step · warmup_steps^-1.5)`)
      — deliberately **not** implemented in step 06; deviation documented
      in its review notes (pre-LN + laptop scale train stably without it).
- [x] UT v3 Eqs. 1–3: scaled dot-product and multi-head attention (causally masked on the decoder)
- [ ] UT v3 Eqs. 4–5: exact post-LN recurrence (Step 11 implements the shared-depth idea with pre-LN instead)
- [ ] UT v3 Eqs. 6–7: fixed sinusoidal position/depth signals at every call (Step 11 uses learned signals as above;
      Step 12 switches token positions to fixed sinusoids but still adds no depth signal)
- [x] UT v3 §2.2 / Appendix C: ACT halting + ponder cost (Step 12, after Graves 2016 Eqs. 5–13;
      the Appendix C listing's pre-pass signal and geometric blend are not copied — see the step's notes)

## Review rules

1. Every step PR updates this file (its section + the mapping table + checklist).
2. PR body explains the change **for a human who hasn't read the code**.
3. Reviewer checks: does the code match what the cited paper section actually says?
