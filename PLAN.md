# Roadmap

Jeder Schritt = eine Datei, max. 100 LOC, lauffähig ohne die anderen.

## Step 2 — Bigram Language Model (`step02_bigram.py`)
**Lernziel:** Was ist ein Language Model überhaupt? Next-Token-Prediction,
Trainings-Loop, Sampling.
- Lookup-Tabelle: Token → Logits über ganzes Vocab
- Cross-Entropy-Loss, SGD/Adam
- Text generieren durch wiederholtes Sampling
- **Baseline-Charakter:** Perplexität davon ist die Untergrenze, gegen die
  wir alle späteren Schritte messen.

## Step 3 — Self-Attention (`step03_attention.py`)
**Lernziel:** Der Kern-Mechanismus.
- Q/K/V-Projektionen, Scores = Q·K^T / sqrt(d)
- Kausale Maske (Zukunft nicht anschauen)
- Softmax → gewichtete Summe der Values
- Bigram + Attention vergleichen

## Step 4 — Multi-Head Attention (`step04_multihead.py`)
**Lernziel:** Warum Köpfe? Warum Position?
- Mehrere Attention-Köpfe parallel, Concat, Output-Projektion
- Positional Embeddings (gelernt) – ohne sie ist Attention permutation-invariant
- Residual-Connection einführen

## Step 5 — Transformer-Block (`step05_block.py`)
**Lernziel:** Die Standard-Architektur-Einheit.
- Pre-LayerNorm, Residual-Streams
- MLP (4x expand, GELU), Dropout
- Block stapeln → tieferes Netz

## Step 6 — Mini-GPT (`step06_gpt.py`)
**Lernziel:** Alles zusammensetzen.
- Hyperparameter (n_layer, n_head, n_embd, block_size)
- Training auf Tiny Shakespeare
- Generation mit Temperature und Top-k
- Sinusoidale Positionsencodings als Alternative kurz zeigen

## Step 7 — BPE-Tokenizer (`step07_bpe.py`)
**Lernziel:** Wie Token wirklich entstehen.
- Byte-Pair-Encoding: Training (Merge-Regeln lernen) + Encode/Decode
- Char-Level vs. BPE-Vocab-Größe/Sequenzlänge Trade-off
- Tokenizer in den Mini-GPT einstecken

## Step 8 — KV-Cache (`step08_kv_cache.py`)
**Lernziel:** Warum Generation O(n²) ist und wie man es fixt.
- K/V vergangener Tokens cachen, nur das neue Token rechnen
- Inkrementelle Generierung vs. Full-Recompute (Speed-Vergleich)

## Step 9 — Encoder-Decoder (`step09_encoder_decoder.py`)
**Lernziel:** Der zweite klassische Transformer-Typ.
- Encoder (bidirektionale Attention) + Decoder (kausal) + Cross-Attention
- Padding-Masken
- Toy-Seq2Seq-Task (z.B. Strings sortieren / reverse)

## Step 10 — Moderne Upgrades (`step10_modern.py`)
**Lernziel:** Was unterscheidet 2017-Transformer von Llama/GPT-NeoX-Style?
- RoPE (rotary position embeddings) statt gelernter Positionen
- RMSNorm statt LayerNorm
- SwiGLU statt GELU-MLP
- Alles optional zuschaltbar, A/B-Vergleich

## Step 11 — Universal (`step11_universal.py`)
**Lernziel:** Ein Modell, viele Aufgaben (T5/Flan-Style).
- Task-Präfixe: `"translate: ..."`, `"classify: ..."`, `"summarize: ..."`
- Multi-Task-Training auf toy tasks
- Einfacher Chat-/CLI-Loop gegen das trainierte Modell
