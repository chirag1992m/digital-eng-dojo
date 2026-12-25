import torch


def test_normalize(m):
    """Every window is scaled by its own mean and std"""
    x = torch.randn(4, 50) * torch.tensor([[1.], [10.], [.1], [3.]]) + torch.tensor([[0.], [100.], [-5.], [7.]])
    z, mean, std = m.normalize(x)
    assert mean.shape == (4, 1) and std.shape == (4, 1), f"mean and std should be (4, 1), got {tuple(mean.shape)} and {tuple(std.shape)}"
    assert z.mean(1).abs().max() < 1e-3 and (z.std(1, unbiased=False) - 1).abs().max() < 1e-2, "each row should end up with mean 0 and std 1"


def test_flat(m):
    """A flat line does not produce NaN"""
    z, _, _ = m.normalize(torch.full((1, 20), 3.0))
    assert torch.isfinite(z).all() and z.abs().max() < 1, "a constant window has std 0. Add eps."


def test_roundtrip(m):
    """denormalize undoes normalize, with and without quantiles"""
    x = torch.randn(3, 20) * 4 + 9
    z, mean, std = m.normalize(x)
    assert torch.allclose(m.denormalize(z, mean, std), x, atol=1e-4), "2-D forecast does not come back to the original scale"
    q = m.denormalize(torch.stack([z, z + 1], -1), mean, std)
    assert q.shape == (3, 20, 2) and torch.allclose(q[..., 0], x, atol=1e-4), "3-D forecast (b, h, q): mean and std need one more axis"


def test_patches(m):
    """The newest value is always in the last patch"""
    x = torch.arange(10).float()[None]
    got = m.make_patches(x, 4, 4)[0].tolist()
    assert got == [[2, 3, 4, 5], [6, 7, 8, 9]], f"10 values, length 4, stride 4: expected [2..5] and [6..9], got {got}. Drop leftovers at the start, not at the end."
    got = m.make_patches(x, 4, 3)[0].tolist()
    assert got == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]], f"stride 3 should overlap by one value, got {got}"


def test_pinball(m):
    """Being too low costs more at the 0.9 quantile"""
    q = torch.tensor([0.1, 0.5, 0.9])
    loss = lambda p, y: [m.quantile_loss(torch.tensor([[[p]]]), torch.tensor([[y]]), q[i:i + 1]).item() for i in range(3)]
    low, high = loss(0.0, 1.0), loss(1.0, 0.0)
    assert torch.allclose(torch.tensor(low), torch.tensor([.1, .5, .9])), f"forecast 0, truth 1: expected 0.1, 0.5, 0.9, got {[round(v, 2) for v in low]}"
    assert torch.allclose(torch.tensor(high), torch.tensor([.9, .5, .1])), f"forecast 1, truth 0: expected 0.9, 0.5, 0.1, got {[round(v, 2) for v in high]}"


def test_pinball_finds_quantile(m):
    """The best constant forecast is the quantile itself"""
    y = torch.linspace(0, 1, 201)[None]
    grid = torch.linspace(0, 1, 101)
    best = grid[torch.stack([m.quantile_loss(g.expand(1, 201, 1), y, torch.tensor([0.9])) for g in grid]).argmin()].item()
    assert abs(best - 0.9) < 0.02, f"over the numbers 0 to 1, the 0.9 quantile is 0.9, but your loss is smallest at {best:.2f}"
