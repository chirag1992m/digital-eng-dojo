import torch
import torch.nn as nn


def patchify(images, p):
    """(b, c, h, w) -> (b, n, c * p * p). Patches in reading order: left to right, then top to bottom."""
    b, c, h, w = images.shape
    x = images.reshape(b, c, h // p, p, w // p, p)
    x = x.permute(0, 2, 4, 1, 3, 5)  # (b, rows, cols, c, p, p)
    return x.reshape(b, (h // p) * (w // p), c * p * p)


def sincos_2d(rows, cols, dim):
    """Fixed positions, (rows * cols, dim). The first half of the numbers encodes the row, the second half the column."""
    def axis(pos, d):
        freq = 1.0 / 10_000 ** (torch.arange(0, d, 2).float() / d)
        a = pos.float()[:, None] * freq[None, :]
        return torch.cat([a.sin(), a.cos()], dim=1)

    r = torch.arange(rows).repeat_interleave(cols)  # 0 0 0 1 1 1 ...
    c = torch.arange(cols).repeat(rows)             # 0 1 2 0 1 2 ...
    return torch.cat([axis(r, dim // 2), axis(c, dim // 2)], dim=1)


class ViT(nn.Module):
    """encoder: any module (b, n, dim) -> (b, n, dim) without a causal mask."""

    def __init__(self, encoder, image_size, channels, p, dim, classes, positions=True):
        super().__init__()
        self.p, self.encoder = p, encoder
        self.embed = nn.Linear(channels * p * p, dim)
        side = image_size // p
        pos = sincos_2d(side, side, dim) if positions else torch.zeros(side * side, dim)
        self.register_buffer("pos", pos)
        self.head = nn.Linear(dim, classes)

    def forward(self, images):
        x = self.embed(patchify(images, self.p)) + self.pos
        x = self.encoder(x)
        return self.head(x.mean(dim=1))  # one vector per image: the average patch
