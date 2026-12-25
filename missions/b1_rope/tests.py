import torch

D = 16


def test_shapes(m):
    """cos and sin are (context_length, head_dim), and position 0 does not rotate"""
    c, s = m.compute_rope_params(D, 10_000, 32)
    assert c.shape == s.shape == (32, D), f"got {tuple(c.shape)}, expected {(32, D)}"
    assert torch.allclose(c[0], torch.ones(D)) and torch.allclose(s[0], torch.zeros(D)), "at position 0 cos must be 1 and sin 0"


def test_frequencies(m):
    """Frequencies run from 1 down to theta ** -(d-2)/d"""
    c, s = m.compute_rope_params(D, 10_000, 4)
    f = torch.atan2(s[1], c[1])[: D // 2]
    assert abs(f[0] - 1) < 1e-5, f"the fastest pair should turn 1 radian per token, got {f[0]:.3f}"
    want = 10_000 ** (-(D - 2) / D)
    assert abs(f[-1] - want) < 1e-6, f"the slowest pair turns {f[-1]:.2e} per token, expected {want:.2e}. The exponent is 2i / head_dim."


def test_norm(m):
    """A rotation keeps the length of every vector"""
    c, s = m.compute_rope_params(D, 10_000, 32)
    x = torch.randn(2, 3, 32, D)
    assert torch.allclose(m.apply_rope(x, c, s).norm(dim=-1), x.norm(dim=-1), atol=1e-4), "lengths changed. Check the sign in (-x2, x1), and which half meets which."


def test_relative(m):
    """q · k depends only on the distance between the two tokens"""
    c, s = m.compute_rope_params(D, 10_000, 64)
    q, k = torch.randn(1, 1, 1, D), torch.randn(1, 1, 1, D)
    at = lambda i, j: (m.apply_rope(q, c, s, i) * m.apply_rope(k, c, s, j)).sum().item()
    assert abs(at(9, 5) - at(40, 36)) < 1e-4, f"distance 4 gives {at(9, 5):.3f} at position 9 but {at(40, 36):.3f} at position 40"
    assert abs(at(9, 5) - at(9, 7)) > 1e-4, "distance 4 and distance 2 give the same score, so nothing rotates"


def test_offset(m):
    """offset picks up where a cached sequence stopped"""
    c, s = m.compute_rope_params(D, 10_000, 32)
    x = torch.randn(1, 2, 10, D)
    a = m.apply_rope(x, c, s)
    b = torch.cat([m.apply_rope(x[:, :, :6], c, s), m.apply_rope(x[:, :, 6:], c, s, offset=6)], 2)
    assert torch.allclose(a, b, atol=1e-5), "rotating tokens 6-9 with offset=6 should equal rotating the full sequence"


def test_scale(m):
    """position_scale squeezes positions"""
    a, _ = m.compute_rope_params(D, 10_000, 32, position_scale=0.5)
    b, _ = m.compute_rope_params(D, 10_000, 32)
    assert torch.allclose(a[10], b[5], atol=1e-5), "with position_scale=0.5, position 10 should look like position 5"
