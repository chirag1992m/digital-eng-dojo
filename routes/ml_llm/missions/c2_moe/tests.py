import torch
import torch.nn.functional as F

B, T, D, H, N = 2, 11, 24, 32, 5


def make(m, k=2):
    return m.MoEFeedForward(D, H, N, k)


def by_hand(a, x, k):
    s = a.gate(x)
    v, i = s.topk(k, -1)
    p = v.softmax(-1)
    every = torch.stack([a.fc3[e](F.silu(a.fc1[e](x)) * a.fc2[e](x)) for e in range(N)], -2)
    return (every.gather(-2, i[..., None].expand(*i.shape, D)) * p[..., None]).sum(-2)


def test_shape(m):
    """Output keeps the shape"""
    y = make(m)(torch.randn(B, T, D))
    assert y is not None and y.shape == (B, T, D), f"got {None if y is None else tuple(y.shape)}"


def test_top1(m):
    """With top_k=1 each token gets exactly its best expert, at weight 1"""
    a, x = make(m, 1), torch.randn(B, T, D)
    d = (a(x) - by_hand(a, x, 1)).abs().max().item()
    assert d < 1e-5, f"off by {d:.4f}. With one winner its weight must be 1: softmax over the kept scores, not over all of them."


def test_top3(m):
    """With top_k=3 the weighted outputs of all three experts are added up"""
    a, x = make(m, 3), torch.randn(B, T, D)
    d = (a(x) - by_hand(a, x, 3)).abs().max().item()
    assert d < 1e-5, f"off by {d:.4f}. Check that you add (index_add_) instead of overwrite, and that each expert uses the weight from its own slot."


def test_load(m):
    """self.load is the share of token slots per expert"""
    a, x = make(m), torch.randn(B, T, D)
    a(x)
    assert a.load is not None, "self.load is not set"
    want = torch.bincount(a.gate(x).topk(2, -1).indices.flatten(), minlength=N) / (B * T * 2)
    assert torch.allclose(a.load, want, atol=1e-5), f"got {[round(v, 3) for v in a.load.tolist()]}, expected {[round(v, 3) for v in want.tolist()]}"


def test_aux(m):
    """The balancing loss is 1 for a uniform router and larger for a lopsided one"""
    a, x = make(m), torch.randn(B, 200, D)
    with torch.no_grad():
        a.gate.weight.mul_(1e-6)
    a(x)
    assert a.aux_loss is not None, "self.aux_loss is not set"
    even = a.aux_loss.item()
    assert abs(even - 1) < 0.02, f"for an almost uniform router the loss is {even:.3f}, expected about 1. Multiply the sum by num_experts."
    with torch.no_grad():
        a.gate.weight.zero_()
        a.gate.weight[0] = 3.0
    a(x.abs())
    assert a.aux_loss.item() > 2, f"one expert wins every token, but the loss is only {a.aux_loss.item():.2f}"


def test_aux_gradient(m):
    """The balancing loss pushes on the router"""
    a = make(m)
    a(torch.randn(B, T, D))
    assert getattr(a.aux_loss, "requires_grad", False), "aux_loss has no gradient. load is a count, so the gradient must flow through the mean softmax probability."
    a.aux_loss.backward()
    assert a.gate.weight.grad is not None and a.gate.weight.grad.abs().sum() > 0, "the gradient does not reach self.gate"
