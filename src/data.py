"""Canonical token-level data pipeline, shared by all step files.

Only boring boilerplate lives here (download, vocab, batching). The steps
import it instead of repeating the same setup; each step's *new concept*
stays inline in its own teaching file.

`TokenData` consumes an already-encoded 1-D id tensor — any tokenizer can
feed it (step 07 plugs in BPE). `CharData` is the character-level special
case used by steps 02–06: it builds the vocab from a raw text and encodes
it one character at a time.
"""

import pathlib
import urllib.request

import torch

DATA_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
            "master/data/tinyshakespeare/input.txt")
CACHE = (pathlib.Path(__file__).resolve().parent.parent
         / "data" / "tinyshakespeare.txt")
FALLBACK = ("To be, or not to be, that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune.\n" * 40)


def load_text(url=DATA_URL, timeout=15):
    """Cache-first corpus load: reuse data/tinyshakespeare.txt once it has
    been downloaded successfully (one good connection is enough, runs stay
    offline-capable afterwards); download into the cache on success; fall
    back to a tiny embedded corpus only when offline and uncached."""
    if CACHE.exists():
        return CACHE.read_text(encoding="utf-8")
    try:
        text = urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8")
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(text, encoding="utf-8")
        return text
    except OSError:
        return FALLBACK


class TokenData:
    """A token stream: split, vocab size, batching. Tokenizer-agnostic."""

    def __init__(self, ids, device="cpu", split=0.9):
        self.device = device
        ids = torch.as_tensor(ids, dtype=torch.long, device=device)
        n = int(split * len(ids))
        self.train, self.val = ids[:n], ids[n:]

    @property
    def vocab_size(self):
        return int(max(self.train.max(), self.val.max())) + 1

    def batch(self, source, block_size, batch_size=64, *, generator=None):
        """Sample x and its next-token targets, optionally with a private RNG."""
        if len(source) <= block_size:
            raise ValueError(
                f"source has {len(source)} tokens but block_size is "
                f"{block_size} — need a corpus long enough to batch over")
        rng_device = self.device if generator is None else generator.device
        ix = torch.randint(len(source) - block_size, (batch_size,),
                           device=rng_device, generator=generator).to(self.device)
        idx = ix.unsqueeze(1) + torch.arange(block_size, device=self.device)
        x = source[idx]          # one vectorized gather, no per-row sync
        y = source[idx + 1]
        return x, y


class CharData(TokenData):
    """Character-level corpus: vocab, encode/decode on top of TokenData."""

    def __init__(self, text, device="cpu", split=0.9):
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        super().__init__([self.stoi[c] for c in text], device, split)

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)
