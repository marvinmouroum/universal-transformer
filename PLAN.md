# Roadmap

Jeder Schritt = eine Datei, max. 100 LOC, lauffähig ohne die anderen.
Ab Step 3 liefert jeder Step-PR zusätzlich sein Modul nach `src/` (kanonische
Implementierung + Test) — das Paket wächst parallel zum Lehrgang, siehe
WORKFLOW.md.

## Step 2 — Bigram Language Model (`step02_bigram.py`)
**Lernziel:** Was ist ein Language Model überhaupt? Next-Token-Prediction,
Trainings-Loop, Sampling.
- Lookup-Tabelle: Token → Logits über ganzes Vocab
- Cross-Entropy-Loss, SGD/Adam
- Text generieren durch wiederholtes Sampling
- **Baseline-Charakter:** Perplexität davon ist der Vergleichswert, gegen den
  wir alle späteren Schritte messen. Ein besseres Modell sollte eine
  niedrigere Perplexität erreichen.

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

## Step 10 — Moderne Architekturvarianten (`step10_modern.py`)
**Lernziel:** Was unterscheidet 2017-Transformer von Llama/GPT-NeoX-Style?
- RoPE (rotary position embeddings) statt gelernter Positionen
- RMSNorm statt LayerNorm
- SwiGLU statt GELU-MLP
- Alles optional zuschaltbar, A/B-Vergleich

_Hinweis:_ Das sind spätere Architekturvarianten, nicht Bestandteile des
Universal-Transformer-Papers.

## Step 11 — Universal Transformer (`step11_universal.py`)
**Lernziel:** Was macht einen Universal Transformer universell?
- Ein Transformer-Block mit **geteilten Gewichten** wird mehrfach angewandt
- Parallel über Positionen, rekurrent über Rechenschritte
- Time-Step-Encoding, damit das Modell seinen Rechenschritt kennt
- Vergleich mit einem gleich großen Transformer ohne Weight Sharing

## Step 12 — Adaptive Computation Time (`step12_act.py`)
**Lernziel:** Verschiedene Tokens dürfen unterschiedlich lange rechnen.
- Halting-Wahrscheinlichkeit pro Position, Remainder und Ponder Cost
- Dynamische Anzahl von Rechenschritten statt fester Tiefe
- Längengeneralisierung auf einer algorithmischen Toy-Aufgabe (z.B. Copy,
  Reverse oder Addition): auf kurzen Sequenzen trainieren, auf längeren testen

_Hinweis zur Umsetzung:_ Umgesetzt sind zwei decoder-only Aufgaben, trainiert mit
Länge 5 und getestet bis Länge 60: der Copy-Task des Papers und ein
In-Context-Lookup (ein gemischtes Wörterbuch, dem eine Kette folgt).
Reverse und Addition wurden nicht versucht. Begründung und Messung im
Step-12-Report.
