import torch
import torch.nn as nn


def test_targets(m):
    """Only answer tokens are scored, and the first one is included"""
    ids = torch.tensor([[10, 11, 12, 20, 21, 0, 0], [10, 11, 20, 21, 22, 23, 0]])
    x, y = m.make_targets(ids, torch.tensor([3, 2]), torch.tensor([5, 6]))
    i = -100
    assert torch.equal(x, ids[:, :-1]), "inputs are ids without the last token"
    want = [[i, i, 20, 21, i, i], [i, 20, 21, 22, 23, i]]
    assert y.tolist() == want, f"expected {want}, got {y.tolist()}. The first answer token is predicted from the last prompt token, so it must be kept."


def test_targets_copy(m):
    """The batch itself is not modified"""
    ids = torch.arange(12).view(2, 6)
    before = ids.clone()
    m.make_targets(ids, torch.tensor([2, 2]), torch.tensor([4, 5]))
    assert torch.equal(ids, before), "ids changed: targets is a view, clone it first"


def _net():
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Sequential(nn.Linear(32, 16), nn.LayerNorm(16)))


def test_identity(m):
    """Adding LoRA does not change the model before training"""
    n, x = _net(), torch.randn(4, 16)
    y = n(x)
    m.add_lora(n, 4, 8)
    assert torch.allclose(n(x), y, atol=1e-6), "the output changed. B must start at zero."
    lora = [p for q in n.modules() if isinstance(q, m.LoRALayer) for p in q.parameters()]
    assert sum(p.abs().sum() > 0 for p in lora) == 2, "A must not be zero too: with A = B = 0 no gradient ever flows"


def test_depth(m):
    """Every nested Linear is wrapped, and only the adapters train"""
    n = _net()
    m.add_lora(n, 4, 8)
    assert sum(isinstance(q, m.LinearWithLoRA) for q in n.modules()) == 2, "expected 2 wrapped layers, one of them nested. Recurse into children."
    got = sum(p.numel() for p in n.parameters() if p.requires_grad)
    assert got == 2 * (16 * 4 + 4 * 32), f"{got} trainable parameters, expected {2 * (16 * 4 + 4 * 32)}. Freeze first, then add the adapters."


def test_scale(m):
    """The update is alpha / rank · x A B"""
    l = m.LoRALayer(8, 6, 4, 12)
    ps = {tuple(p.shape): p for p in l.parameters()}
    A, B = ps[(8, 4)], ps[(4, 6)]
    nn.init.normal_(B)
    x = torch.randn(3, 8)
    assert torch.allclose(l(x), 3 * x @ A @ B, atol=1e-5), "check the factor alpha / rank and the order A, then B"
