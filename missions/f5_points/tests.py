import torch


def test_scale(m):
    """Moving and enlarging a cloud changes nothing"""
    x = torch.randn(2, 50, 3) * torch.tensor([3., 1., .5])
    a = m.center_and_scale(x)
    assert abs(a.norm(dim=-1).max().item() - 1) < 1e-4, "the farthest point should be at distance 1"
    assert torch.allclose(a, m.center_and_scale(x * 7 + 4), atol=1e-4), "a moved and enlarged copy should give the same result"
    r = a[0].std(0)
    assert r[0] / r[2] > 3, "the proportions changed. Use one scale for all three axes, or a cone becomes a different cone."


def test_farthest_line(m):
    """On a line, the picks spread out"""
    x = torch.zeros(1, 9, 3)
    x[0, :, 0] = torch.tensor([0., 1, 2, 3, 4, 5, 6, 7, 9])
    got = m.farthest_points(x, 3)[0].tolist()
    assert got == [0, 8, 4], f"points at 0 to 7 and 9: start at 0, then 9, then 4 (4 away from the nearest pick). Expected indices [0, 8, 4], got {got}"


def test_farthest_batch(m):
    """Each cloud gets its own picks, without repeats"""
    x = torch.randn(3, 40, 3)
    i = m.farthest_points(x, 10)
    assert i.shape == (3, 10) and i.dtype == torch.long, f"expected (3, 10) integers, got {tuple(i.shape)} {i.dtype}"
    assert all(len(set(r)) == 10 for r in i.tolist()), "a point was chosen twice"
    for b in range(3):
        assert torch.equal(m.farthest_points(x[b:b + 1], 10)[0], i[b]), "a cloud gets different picks when it is alone. Did you mix up the batch?"


def test_group(m):
    """Groups hold the nearest points, relative to the centre"""
    x = torch.randn(2, 30, 3)
    c = x[:, :4]
    g = m.group(x, c, 5)
    assert g.shape == (2, 4, 5, 3), f"expected (2, 4, 5, 3), got {tuple(g.shape)}"
    assert (g.norm(dim=-1).amin(-1) < 1e-5).all(), "a centre is its own nearest point, so one entry should be (0, 0, 0). Subtract the centre."
    want = torch.cdist(c, x).topk(5, largest=False).values.amax(-1)
    assert torch.allclose(g.norm(dim=-1).amax(-1), want, atol=1e-4), "these are not the 5 nearest points"


def test_pool(m):
    """pool ignores the order of the points"""
    f = torch.randn(2, 4, 6, 8)
    a = m.pool(f)
    assert a.shape == (2, 4, 8), f"expected (2, 4, 8), got {tuple(a.shape)}"
    assert torch.allclose(a, m.pool(f[:, :, torch.randperm(6)]), atol=1e-5), "the result depends on the order"
