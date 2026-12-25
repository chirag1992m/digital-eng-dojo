import torch


def test_grid(m):
    """At most 2^bits - 1 levels, symmetric, largest weight exact"""
    w = torch.randn(32, 64)
    for b in (2, 4, 8):
        q = m.quantize(w, b)
        n = len(torch.unique(torch.round(q / q.abs().max() * (2 ** (b - 1) - 1))))
        assert n <= 2**b - 1, f"{b} bits: {n} levels"
        assert torch.allclose(q.abs().max(), w.abs().max()), f"{b} bits: the largest weight should map to itself, because it defines the scale"


def test_error_bound(m):
    """No weight moves by more than half a step"""
    w = torch.randn(32, 64)
    step = w.abs().max() / 7
    d = (m.quantize(w, 4) - w).abs().max()
    assert d <= step / 2 + 1e-5, f"largest error {d:.3f}, half a step is {step / 2:.3f}. Round, do not truncate."


def test_groups(m):
    """An outlier only hurts its own group"""
    w = torch.randn(4, 64)
    w[1, 5] = 100.0
    q = m.quantize(w, 4, 32)
    assert q.shape == w.shape, f"shape changed to {tuple(q.shape)}"
    ref = m.quantize(w[1:2, 32:], 4)
    assert torch.allclose(q[1, 32:], ref[0], atol=1e-5), "row 1, inputs 32-63 share no group with the outlier, but were rounded with its scale. Group along the input dimension (dim 1)."
    assert q[1, :32].abs().gt(0).sum() == 1, "inside the outlier's group everything else should round to 0. Is the scale taken per group?"


def test_zero_group(m):
    """An all-zero group does not produce NaN"""
    w = torch.randn(2, 64)
    w[0, :32] = 0
    assert torch.isfinite(m.quantize(w, 4, 32)).all() and torch.isfinite(m.quantize(torch.zeros(4, 8), 4)).all(), "0 / 0: clamp the scale"


def test_ste(m):
    """Straight-through: quantised values, identity gradient"""
    w = torch.randn(4, 32, requires_grad=True)
    q = m.quantize_ste(w, 3, 32)
    assert torch.allclose(q, m.quantize(w, 3, 32), atol=1e-6), "forward values must be the quantised ones"
    q.sum().backward()
    assert w.grad is not None and torch.allclose(w.grad, torch.ones_like(w), atol=1e-5), "the gradient should be 1 for every weight: w + (q - w).detach()"


def test_storage(m):
    """Scales cost storage too"""
    assert m.bits_per_weight(4) == 4
    got = m.bits_per_weight(4, 32)
    assert abs(got - 4.5) < 1e-9, f"4 bits plus a 16-bit scale per 32 weights is 4.5 bits, got {got}"
