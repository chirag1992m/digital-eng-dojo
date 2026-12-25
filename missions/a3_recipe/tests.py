import math
import torch
import torch.nn as nn


def test_warmup(m):
    """Warmup is linear and reaches the peak at warmup_steps"""
    f = lambda s: m.lr_at(s, 100, 1.0, 10, initial_lr=0.0, min_lr=0.1)
    assert abs(f(0)) < 1e-9, f"step 0 should give initial_lr, got {f(0)}"
    assert abs(f(5) - 0.5) < 1e-6, f"halfway through warmup should be half the peak, got {f(5):.4f}"
    assert abs(f(10) - 1.0) < 1e-6, f"step == warmup_steps should give the peak, got {f(10):.4f}"


def test_cosine(m):
    """The cosine starts after warmup, passes the midpoint and ends at min_lr"""
    f = lambda s: m.lr_at(s, 110, 1.0, 10, initial_lr=0.0, min_lr=0.1)
    assert abs(f(60) - 0.55) < 1e-6, f"halfway down should be (peak + min) / 2 = 0.55, got {f(60):.4f}. Measure progress from the end of warmup, not from step 0."
    assert abs(f(110) - 0.1) < 1e-6, f"the last step should give min_lr, got {f(110):.4f}"


def params():
    a, b = nn.Parameter(torch.zeros(3)), nn.Parameter(torch.zeros(4))
    a.grad, b.grad = torch.full((3,), 3.0), torch.full((4,), 4.0)
    return [a, b, nn.Parameter(torch.zeros(2))]


def test_clip_global(m):
    """Clips by the global norm and keeps the direction"""
    p = params()
    want = math.sqrt(27 + 64)
    n = float(m.clip_grad_norm(p, 1.0))
    assert abs(n - want) < 1e-4, f"returned {n:.3f}, expected the norm before clipping, {want:.3f}"
    r = (p[0].grad[0] / p[1].grad[0]).item()
    assert abs(r - 0.75) < 1e-4, f"the ratio between two tensors changed from 0.75 to {r:.2f}. You are clipping each tensor on its own."
    now = math.sqrt(sum(x.grad.pow(2).sum().item() for x in p[:2]))
    assert abs(now - 1) < 1e-3, f"after clipping the global norm is {now:.3f}, expected 1"


def test_clip_small(m):
    """Leaves small gradients alone"""
    p = params()
    m.clip_grad_norm(p, 100.0)
    assert torch.allclose(p[0].grad, torch.full((3,), 3.0)), "gradients below max_norm must not be scaled up"


def test_groups(m):
    """Weight decay on matrices, none on biases and norm scales"""
    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4), nn.Linear(4, 2, bias=False))
    g = m.param_groups(model, 0.1)
    where = {id(p): grp["weight_decay"] for grp in g for p in grp["params"]}
    assert len(where) == len(list(model.parameters())), "every parameter must be in exactly one group"
    for n, p in model.named_parameters():
        want = 0.1 if p.dim() >= 2 else 0.0
        assert where[id(p)] == want, f"{n} (shape {tuple(p.shape)}) has weight decay {where[id(p)]}, expected {want}"
