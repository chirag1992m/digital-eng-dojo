"""Fast helpers around the player's BPE merges."""
import numpy as np
import torch
from .data import _text


def text():
    return _text()


def encode_fast(ids, merges):
    """Applies merges in training order to a whole corpus. Same result as merging pair by pair, left to right."""
    a = np.asarray(ids, dtype=np.int64)
    for (p, q), new in merges.items():
        hit = np.flatnonzero((a[:-1] == p) & (a[1:] == q))
        if p == q and len(hit):  # runs such as "aaaa": take every second match in a run
            start = np.r_[True, np.diff(hit) != 1]
            first = np.maximum.accumulate(np.where(start, hit, 0))
            hit = hit[(hit - first) % 2 == 0]
        if len(hit):
            a[hit] = new
            a = np.delete(a, hit + 1)
    return a


class TokenData:
    """Same interface as lab.data.Chars, for any list of token ids. The split is made on bytes, before encoding."""

    def __init__(self, merges, vocab, device="cpu"):
        raw = text().encode("utf-8")
        n = int(0.9 * len(raw))
        self.vocab = vocab
        self.train = torch.tensor(encode_fast(list(raw[:n]), merges), device=device)
        self.val = torch.tensor(encode_fast(list(raw[n:]), merges), device=device)
        self.bytes_per_token = len(raw[n:]) / len(self.val)

    def batch(self, split="train", bs=64, ctx=128, gen=None):
        d = self.train if split == "train" else self.val
        i = torch.randint(len(d) - ctx - 1, (bs,), generator=gen).to(d.device)
        w = d[i[:, None] + torch.arange(ctx + 1, device=d.device)]
        return w[:, :-1], w[:, 1:]
