"""TinyStories as characters: 22 MB, so that a 40-second run cannot memorise it. Downloaded once to workspace/cache."""
import json, urllib.request
import torch
from .data import Chars
from .harness import WORK

REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
URL = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}/TinyStoriesV2-GPT4-valid.txt"
ALPHABET = "\n" + "".join(chr(c) for c in range(32, 127))  # 96 symbols, everything else is dropped
VOCAB = len(ALPHABET)


class Stories(Chars):
    def __init__(self, device="cpu", lab=None):
        out = WORK / "cache" / "tinystories-valid.txt"
        if not out.exists():
            if lab:
                lab.status("Downloading TinyStories (22 MB, first run only)")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part")
            with urllib.request.urlopen(URL) as r:
                tmp.write_bytes(r.read())
            tmp.replace(out)
        raw = torch.frombuffer(bytearray(out.read_bytes().replace(b"<|endoftext|>\n", b"")), dtype=torch.uint8)
        table = torch.full((256,), -1, dtype=torch.long)
        for i, c in enumerate(ALPHABET):
            table[ord(c)] = i
        ids = table[raw.long()]
        ids = ids[ids >= 0].to(device)
        self.chars, self.vocab, self.stoi = list(ALPHABET), VOCAB, {c: i for i, c in enumerate(ALPHABET)}
        self.train, self.val = ids[:-1_000_000], ids[-1_000_000:]
