import torch
from lab.beyond import Encoder


def _model(m):
    torch.manual_seed(0)
    return m.TableModel(Encoder(32, 2, 4), feats=6, dim=32).eval()


def test_no_label_leak(m):
    """Changing test labels in y does not change output logits at all"""
    net = _model(m)
    x = torch.randn(2, 20, 6)
    y1 = torch.randint(2, (2, 20))
    y2 = y1.clone()
    y2[:, 12:] = 1 - y2[:, 12:]
    d = (net(x, y1, 12) - net(x, y2, 12)).abs().max().item()
    assert d < 1e-6, f"flipping test labels in y changed logits by {d:.4f}"


def test_scale_ignores_test(m):
    """Shifting test rows does not change the scaling of training rows"""
    x1 = torch.randn(2, 20, 6)
    x2 = x1.clone()
    x2[:, 12:] += 500.0
    s1, s2 = m.scale_columns(x1, 12), m.scale_columns(x2, 12)
    d = (s1[:, :12] - s2[:, :12]).abs().max().item()
    assert d < 1e-5, f"test rows shifted training column scaling by {d:.4f}"


def test_mask_isolates_test(m):
    """Test rows attend to training rows and themselves, never to other test rows"""
    mask = m.table_mask(10, 16)
    assert mask.shape == (16, 16), f"wrong shape {tuple(mask.shape)}"
    assert mask[:, :10].all(), "every row must be able to read all training rows"
    sub = mask[10:, 10:]
    assert torch.equal(sub, torch.eye(6, dtype=torch.bool)), "test rows must not attend to other test rows"


def test_single_matches_batch(m):
    """Predicting one test row alone matches predicting it inside a test batch"""
    net = _model(m)
    x = torch.randn(1, 20, 6)
    y = torch.randint(2, (1, 20))
    y[:, 12:] = 2
    batch_out = net(x, y, 12)[:, 0]
    single_out = net(x[:, :13], y[:, :13], 12)[:, 0]
    d = (batch_out - single_out).abs().max().item()
    assert d < 1e-4, f"single-row prediction differs from batched prediction by {d:.4f}"
