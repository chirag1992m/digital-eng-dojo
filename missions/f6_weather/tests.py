import math
import torch


def test_weights(m):
    """Rows near the poles count less"""
    w = m.lat_weights(4)
    c = torch.tensor([math.cos(math.radians(a)) for a in (-67.5, -22.5, 22.5, 67.5)])
    assert w.shape == (4,) and abs(w.mean().item() - 1) < 1e-5, "one weight per row, with mean 1"
    assert torch.allclose(w, c / c.mean(), atol=1e-4), f"4 rows are centred at -67.5, -22.5, 22.5 and 67.5 degrees. Expected {[round(v, 3) for v in (c / c.mean()).tolist()]}, got {[round(v, 3) for v in w.tolist()]}"


def test_loss(m):
    """The same mistake costs more at the equator than at a pole"""
    t = torch.zeros(1, 3, 8, 16)
    pole, eq = t.clone(), t.clone()
    pole[:, :, 0], eq[:, :, 4] = 1, 1
    a, b = m.weighted_mse(pole, t).item(), m.weighted_mse(eq, t).item()
    assert b > 3 * a > 0, f"error in the top row costs {a:.3f}, at the equator {b:.3f}"
    assert abs(m.weighted_mse(t + 2, t).item() - 4) < 1e-4, "an error of 2 everywhere should give 4"


def test_east_west(m):
    """The left edge continues the right edge"""
    x = torch.arange(32).float().view(1, 1, 4, 8)
    y = m.sphere_pad(x, 1)
    assert y.shape == (1, 1, 6, 10), f"expected (1, 1, 6, 10), got {tuple(y.shape)}"
    assert torch.equal(y[0, 0, 1:5, 0], x[0, 0, :, -1]) and torch.equal(y[0, 0, 1:5, -1], x[0, 0, :, 0]), "the extra column on the left is the last column of the map, and the other way round"
    assert torch.equal(y[0, 0, 1:5, 1:9], x[0, 0]), "the map itself must stay as it is"


def test_poles(m):
    """Across a pole you arrive half a turn away"""
    x = torch.arange(64).float().view(1, 1, 8, 8)
    y = m.sphere_pad(x, 2)[0, 0]
    r = lambda row: x[0, 0, row].roll(4).tolist()
    assert y[1, 2:10].tolist() == r(0), "directly beyond the top edge comes row 0 again, shifted by half a turn"
    assert y[0, 2:10].tolist() == r(1), "two rows beyond the edge comes row 1. The order is reversed."
    assert y[10, 2:10].tolist() == r(7) and y[11, 2:10].tolist() == r(6), "the bottom edge works the same way, with rows 7 and 6"


def test_rollout(m):
    """Each step starts from the last result"""
    x = torch.ones(2, 3, 4, 8)
    out = m.rollout(lambda s: s, x, 3)
    assert out.shape == (2, 3, 3, 4, 8), f"expected (2, 3, 3, 4, 8), got {tuple(out.shape)}"
    got = out[0, :, 0, 0, 0].tolist()
    assert got == [2, 4, 8], f"with a change equal to the state, 1 becomes 2, 4, 8. Got {got}"
    assert (x == 1).all(), "the start state was changed in place"
