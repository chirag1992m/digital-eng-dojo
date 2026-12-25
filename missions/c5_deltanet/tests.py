import torch
import torch.nn.functional as F

B, T, D, H = 2, 9, 32, 4


def case(m, **kw):
    a = m.GatedDeltaNet(D, D, H, **kw).double()
    d = D // H
    r = lambda: F.normalize(torch.randn(B, H, T, d).double(), dim=-1)
    return a, r(), r(), torch.randn(B, H, T, d).double(), torch.rand(B, H, T).double(), torch.rand(B, H, T).double(), torch.zeros(B, H, d, d).double()


def slow(q, k, v, alpha, beta, delta):
    y = torch.zeros_like(q)
    for b in range(B):
        for h in range(H):
            S = torch.zeros(q.shape[-1], q.shape[-1]).double()
            for t in range(T):
                S = alpha[b, h, t] * S
                e = v[b, h, t] - (S @ k[b, h, t] if delta else 0)
                S = S + beta[b, h, t] * torch.outer(e, k[b, h, t])
                y[b, h, t] = S @ q[b, h, t]
    return y


def test_overwrite(m):
    """Writing the same key twice leaves only the second value (beta = 1, alpha = 1)"""
    a, q, k, v, al, be, S = case(m)
    k = k[:, :, :1].expand_as(k)
    out = a.scan(k, k, v, torch.ones_like(al), torch.ones_like(be), S)
    assert out is not None, "scan returns None"
    d = (out[0][:, :, -1] - v[:, :, -1]).abs().max().item()
    assert d < 1e-6, f"off by {d:.3f}. Subtract what the memory already predicts for this key before you write."


def test_matches(m):
    """All outputs match the recurrence, with decay and write strength"""
    a, *x, S = case(m)
    y, _ = a.scan(*x, S)
    assert y.shape == x[0].shape, f"got {tuple(y.shape)}, expected {tuple(x[0].shape)}"
    d = (y - slow(*x, True)).abs().max().item()
    assert d < 1e-6, f"off by {d:.3f}. Order: decay, predict, correct, write, read."


def test_no_delta(m):
    """delta=False is the plain decayed sum"""
    a, *x, S = case(m, delta=False)
    d = (a.scan(*x, S)[0] - slow(*x, False)).abs().max().item()
    assert d < 1e-6, f"off by {d:.3f}. Without the delta rule, write v_t itself."


def test_state_carries(m):
    """Splitting the sequence and passing the state on gives the same result"""
    a, q, k, v, al, be, S = case(m)
    full, S_full = a.scan(q, k, v, al, be, S)
    y1, S1 = a.scan(*(z[:, :, :4] for z in (q, k, v, al, be)), S)
    y2, S2 = a.scan(*(z[:, :, 4:] for z in (q, k, v, al, be)), S1)
    assert torch.allclose(torch.cat([y1, y2], 2), full), "the second half is different. Return the final S."
    assert torch.allclose(S2, S_full), "the final state is different"


def test_streaming(m):
    """The whole layer decodes token by token with a state of fixed size"""
    a, x = m.GatedDeltaNet(D, D, H).eval(), torch.randn(B, T, D)
    full = a(x)
    a.reset_cache()
    y = torch.cat([a(x[:, t:t + 1], use_cache=True) for t in range(T)], 1)
    assert (y - full).abs().max() < 1e-4, "streaming and full pass differ"
    assert a.state.shape == (B, H, D // H, D // H), f"state is {tuple(a.state.shape)}"
