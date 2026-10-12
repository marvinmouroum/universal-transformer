"""Canonical byte-pair encoding (Sennrich et al. 2016; GPT-2's tokenizer
family). Not part of either paper under review — this is the engineering
layer that decides what a "token" even is.

Training: start from single characters and repeatedly replace the most
frequent adjacent pair with a fresh id — one row in the `merges` table
per new vocabulary entry. Encoding replays the merges in learned order
(order matters: `th` then `e` builds `the` differently than the reverse).
Decoding is a plain lookup: every id maps back to the string it was
built from.

The trade-off this buys: larger vocab = fewer tokens per text = more
characters inside the same `block_size` context window, at the cost of
an embedding table that grows linearly with the vocab.

Teaching simplification (vs GPT-2's byte-level BPE): the base alphabet
is the corpus's characters, so `encode` raises KeyError outside it —
byte-level vocabularies exist precisely to make that impossible.
"""

from collections import Counter


def _merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of pair with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Character-seeded BPE: vocab = base chars + learned merge rules."""

    def __init__(self, base_chars, merges):
        self.itos = {i: ch for i, ch in enumerate(base_chars)}
        for (a, b), new_id in merges:             # every id maps to a string
            self.itos[new_id] = self.itos[a] + self.itos[b]
        self.stoi = {ch: i for i, ch in self.itos.items() if len(ch) == 1}
        self.merges = list(merges)                # list of ((a, b), new_id)

    @classmethod
    def train(cls, text, vocab_size):
        """Learn up to vocab_size - len(alphabet) merges from `text`;
        vocab_size is an upper bound — training stops early if every
        adjacent pair has been merged away (tiny/degenerate texts)."""
        base = sorted(set(text))
        base_stoi = {ch: i for i, ch in enumerate(base)}
        ids = [base_stoi[c] for c in text]
        merges = []
        for new_id in range(len(base), vocab_size):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            best, _ = pairs.most_common(1)[0]
            merges.append((best, new_id))
            ids = _merge(ids, best, new_id)
        return cls(base, merges)

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text):
        ids = [self.stoi[c] for c in text]
        for (a, b), new_id in self.merges:        # replay in learned order
            ids = _merge(ids, (a, b), new_id)
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)
