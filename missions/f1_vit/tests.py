import torch
import torch.nn as nn


def test_shape(m):
    """patchify returns one row per patch"""
    x = m.patchify(torch.randn(2, 3, 8, 12), 4)
    assert x.shape == (2, 6, 48), f"8 x 12 pixels, 3 channels, patch 4 should give (2, 6, 48), got {tuple(x.shape)}"


def test_order(m):
    """Patches come in reading order, and each holds its own pixels"""
    img = torch.arange(6 * 4 * 2).float().view(1, 2, 4, 6)
    x = m.patchify(img, 2)
    for i, (r, c) in enumerate([(0, 0), (0, 2), (0, 4), (2, 0), (2, 2), (2, 4)]):
        want = img[0, :, r:r + 2, c:c + 2].flatten()
        assert torch.equal(x[0, i], want), f"patch {i} should be the block at row {r}, column {c}. A reshape without permute cuts strips, not blocks."


def test_positions(m):
    """Row and column each fill half of the position vector"""
    p = m.sincos_2d(2, 3, 16)
    assert p.shape == (6, 16), f"expected (6, 16), got {tuple(p.shape)}"
    assert torch.allclose(p[0, :8], p[2, :8]) and not torch.allclose(p[0, 8:], p[2, 8:]), "patches 0 and 2 share a row: same first half, different second half"
    assert torch.allclose(p[1, 8:], p[4, 8:]) and not torch.allclose(p[1, :8], p[4, :8]), "patches 1 and 4 share a column: same second half, different first half"
    assert torch.cdist(p, p).add(torch.eye(6) * 9).min() > 1e-3, "two patches have the same position"


def test_model(m):
    """The model returns one row of class scores per image"""
    net = m.ViT(nn.Identity(), 8, 1, 4, 16, 5)
    out = net(torch.randn(3, 1, 8, 8))
    assert out.shape == (3, 5), f"expected (3, 5), got {tuple(out.shape)}"


def test_uses_positions(m):
    """Positions reach the encoder, and they can be switched off"""
    seen = {}

    class Spy(nn.Module):
        def forward(self, x):
            seen["x"] = x
            return x
    x = torch.randn(1, 1, 8, 8).expand(1, 1, 8, 8)
    for on in (True, False):
        net = m.ViT(Spy(), 8, 1, 4, 16, 5, positions=on)
        net(x)
        got = seen["x"][0] - net.embed(m.patchify(x, 4))[0]
        want = m.sincos_2d(2, 2, 16) if on else torch.zeros(4, 16)
        assert torch.allclose(got, want, atol=1e-5), f"positions={on}: the encoder input should be embedded patches plus self.pos"
