# Universal Transformer — from scratch

Ein Transformer, komplett von Grund auf in PyTorch – rein educational, in kleinen
Schritten (max. 100 Zeilen Code pro Schritt), von simpel zu komplex.

## Idee

Jeder Schritt ist **eine eigenständig lauffähige Datei**. Du kannst jede Datei
allein lesen und ausführen – kein import-Gewürm zwischen Schritten. Am Ende
steht ein "Universal Transformer", der verschiedene Aufgaben (Translation,
Klassifikation, Generierung) mit einem Modell über Task-Präfixe löst.

## Schritte

Siehe [PLAN.md](PLAN.md) für die komplette Roadmap mit Lernzielen.

| Schritt | Thema |
|---|---|
| 02 | Bigram Language Model (die simple Baseline) |
| 03 | Self-Attention from scratch |
| 04 | Multi-Head Attention + Positional Embeddings |
| 05 | Transformer-Block (LayerNorm, Residuals, MLP) |
| 06 | Kompletter Mini-GPT |
| 07 | BPE-Tokenizer |
| 08 | KV-Cache |
| 09 | Encoder-Decoder + Cross-Attention |
| 10 | RoPE, RMSNorm, SwiGLU |
| 11 | Universal: ein Modell, viele Tasks |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch
```

Dann beliebigen Schritt ausführen:

```bash
python step02_bigram.py
```

## Konventionen

- Max. 100 Zeilen Code pro Schritt
- Kommentare erklären das *Warum*, nicht nur das *Was*
- Keine Frameworks (kein HuggingFace, kein PyTorch Lightning) – nur PyTorch
