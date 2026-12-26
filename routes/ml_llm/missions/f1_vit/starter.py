import torch
import torch.nn as nn


def patchify(images, p):
    """Cut images into non-overlapping p x p patches in reading order (left to right, top to bottom).
    (b, c, h, w) -> (b, n, c * p * p) where n = (h // p) * (w // p)."""
    b, c, h, w = images.shape
    # TODO 1:
    #   1. reshape to (b, c, h // p, p, w // p, p)
    #   2. permute(0, 2, 4, 1, 3, 5) -> (b, h // p, w // p, c, p, p)
    #   3. reshape to (b, (h // p) * (w // p), c * p * p)
    raise NotImplementedError


def sincos_2d(rows, cols, dim):
    """Fixed 2D sin/cos positions, shape (rows * cols, dim) (dim divisible by 4).
    First half encodes patch row r, second half encodes patch column c, matching patchify order."""
    def axis(pos, d):
        freq = 1.0 / 10_000 ** (torch.arange(0, d, 2).float() / d)
        a = pos.float()[:, None] * freq[None, :]
        return torch.cat([a.sin(), a.cos()], dim=1)

    # TODO 2: build 1D index tensors r (0 0 ... 1 1 ...) and c (0 1 ... 0 1 ...) of length rows * cols,
    #         pass each through axis(..., dim // 2), and concatenate along dim=1.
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
        """(b, c, h, w) -> (b, classes): patchify -> embed + pos -> encoder -> mean(dim=1) -> head."""
        # TODO 3: x = self.embed(patchify(images, self.p)) + self.pos -> self.encoder(x) -> global mean pool -> self.head
        raise NotImplementedError
