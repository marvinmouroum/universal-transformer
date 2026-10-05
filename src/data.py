"""Canonical character-level data pipeline, shared by all step files.

Only boring boilerplate lives here (download, vocab, batching). The steps
import it instead of repeating the same setup; each step's *new concept*
stays inline in its own teaching file.
"""

import urllib.request

import torch

DATA_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
            "master/data/tinyshakespeare/input.txt")
FALLBACK = ("To be, or not to be, that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune.\n" * 40)


def load_text(url=DATA_URL, timeout=15):
    """Download the corpus; fall back to a tiny embedded one when offline."""
    try:
        return urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8")
    except OSError:
        return FALLBACK


class CharData:
    """Character-level corpus: vocab, encode/decode, split, batches."""

    def __init__(self, text, device="cpu", split=0.9):
        self.device = device
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        ids = torch.tensor([self.stoi[c] for c in text],
                           dtype=torch.long, device=device)
        n = int(split * len(ids))
        self.train, self.val = ids[:n], ids[n:]

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def batch(self, source, block_size, batch_size=64):
        """x = block_size chars starting at i; y = the same window shifted 1."""
        ix = torch.randint(len(source) - block_size, (batch_size,),
                           device=self.device)
        idx = ix.unsqueeze(1) + torch.arange(block_size, device=self.device)
        x = source[idx]          # one vectorized gather, no per-row sync
        y = source[idx + 1]
        return x, y
