import torch
from lab.beyond import Encoder

B, N, T, F = 2, 10, 4, 3


def make(m):
    torch.manual_seed(0)
    return m.TableModel(Encoder(32, 2, 2), F, 32).eval()


def data():
    return torch.randn(B, N + T, F) * torch.tensor([1., 50., .01]) + 7, torch.randint(2, (B, N + T))


def test_scale(m):
    """Columns are scaled with the training rows only"""
    x, _ = data()
    z = m.scale_columns(x, N)
    assert z.shape == x.shape and z[:, :N].mean(1).abs().max() < 1e-3, "training rows should have mean 0 in every column"
    y = x.clone()
    y[:, N:] += 100
    assert torch.allclose(m.scale_columns(y, N)[:, :N], z[:, :N], atol=1e-4), "changing the test rows changed the scaled training rows. That is a leak."
    assert m.scale_columns(y, N).abs().max() <= 5, "clip to the range -5 to 5"


def test_mask(m):
    """Who may read whom"""
    k = m.table_mask(2, 4).int().tolist()
    want = [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]]
    assert k == want, f"2 training and 2 test rows: expected {want}, got {k}"


def test_no_label_leak(m):
    """Test labels do not change the predictions"""
    net, (x, y) = make(m), data()
    z = y.clone()
    z[:, N:] = 1 - z[:, N:]
    d = (net(x, y, N) - net(x, z, N)).abs().max().item()
    assert d < 1e-5, "flipping the test labels changed the predictions. The model can read the answers."


def test_label_used(m):
    """Training labels do change the predictions"""
    net, (x, y) = make(m), data()
    z = y.clone()
    z[:, :N] = 1 - z[:, :N]
    assert (net(x, y, N) - net(x, z, N)).abs().max() > 1e-4, "the training labels have no effect"


def test_order(m):
    """Shuffling the training rows changes nothing"""
    net, (x, y) = make(m), data()
    o = torch.cat([torch.randperm(N), torch.arange(N, N + T)])
    assert torch.allclose(net(x, y, N), net(x[:, o], y[:, o], N), atol=1e-4), "the order of the rows matters. Did you add positions?"


def test_alone(m):
    """A test row gets the same prediction alone and in company"""
    net, (x, y) = make(m), data()
    a, b = net(x, y, N)[:, :1], net(x[:, :N + 1], y[:, :N + 1], N)
    assert torch.allclose(a, b, atol=1e-4), "the other test rows influence this one"
