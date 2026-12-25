import torch
import torch.nn as nn


def patchify(images, p):
    """(b, c, h, w) -> (b, n, c * p * p). Patches in reading order: left to right, then top to bottom."""
    b, c, h, w = images.shape
    # TODO 1: split height and width into (blocks, p), bring the two block axes to the front, flatten the rest
    raise NotImplementedError


def sincos_2d(rows, cols, dim):
    """Fixed positions, (rows * cols, dim). The first half of the numbers encodes the row, the second half the column."""
    def axis(pos, d):
        freq = 1.0 / 10_000 ** (torch.arange(0, d, 2).float() / d)
        a = pos.float()[:, None] * freq[None, :]
        return torch.cat([a.sin(), a.cos()], dim=1)

    # TODO 2: the row and the column of every patch, in the order of patchify, each through axis()
    raise NotImplementedError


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
        # TODO 3: patches -> embed -> add positions -> encoder -> average over the patches -> head
        raise NotImplementedError
