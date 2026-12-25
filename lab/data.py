import functools
import torch
from .harness import ROOT


@functools.lru_cache(maxsize=None)
def _text():
    return (ROOT / "data" / "tinyshakespeare.txt").read_text()


class Chars:
    """Tiny Shakespeare, one token per character, last 10% held out."""

    def __init__(self, device="cpu"):
        text = _text()
        self.chars = sorted(set(text))
        self.vocab = len(self.chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        ids = torch.tensor([self.stoi[c] for c in text], dtype=torch.long, device=device)
        n = int(0.9 * len(ids))
        self.train, self.val = ids[:n], ids[n:]

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.chars[int(i)] for i in ids)

    def batch(self, split="train", bs=64, ctx=128, gen=None):
        d = self.train if split == "train" else self.val
        i = torch.randint(len(d) - ctx - 1, (bs,), generator=gen).to(d.device)
        w = d[i[:, None] + torch.arange(ctx + 1, device=d.device)]
        return w[:, :-1], w[:, 1:]
