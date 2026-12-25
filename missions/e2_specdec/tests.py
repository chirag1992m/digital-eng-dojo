import torch

V = 6


def dist(seed, n):
    return torch.softmax(1.5 * torch.randn(n, V, generator=torch.Generator().manual_seed(seed)), -1)


def test_residual(m):
    """Residual puts mass only where the target wants more"""
    p, q = torch.tensor([.5, .3, .2]), torch.tensor([.2, .6, .2])
    r = m.residual(p, q)
    assert torch.allclose(r, torch.tensor([1., 0., 0.]), atol=1e-5), f"expected [1, 0, 0], got {r.tolist()}: clamp p - q at 0, then renormalise"
    assert torch.isfinite(m.residual(p, p)).all(), "p equal to q gives 0 / 0. Return p in that case."


def test_accept_all(m):
    """Identical models: every draft is accepted, plus one free token"""
    p = dist(1, 5)
    d = [int(torch.multinomial(p[i], 1)) for i in range(4)]
    for _ in range(20):
        out = m.verify(d, p[:4], p)
        assert len(out) == 5, f"got {len(out)} tokens for k = 4, expected 5. The target's last distribution gives one more token for free."
        assert out[:4] == d, "accepted tokens must be the draft's"


def test_reject(m):
    """A token that the target finds impossible stops the round"""
    p = dist(2, 4)
    p[1, 3] = 0
    p[1] /= p[1].sum()
    p[0] = torch.eye(V)[2]
    q = dist(3, 3)
    q[0] = torch.eye(V)[2]
    for _ in range(20):
        out = m.verify([2, 3, 0], q, p)
        assert len(out) == 2 and out[0] == 2 and out[1] != 3, f"token 2 has target probability 0, so the result is [2, <replacement>], got {out}"


def _freq(m, k, n=6000):
    q, p, g = dist(4, k), dist(5, k + 1), torch.Generator().manual_seed(0)
    c = torch.zeros(V)
    dr = torch.stack([torch.multinomial(q[i], n, True, generator=g) for i in range(k)], 1).tolist()
    for d in dr:
        c[m.verify(d, q, p, g)[0]] += 1
    return c / n, p[0], q[0]


def test_exact(m):
    """The output follows the target's distribution, not the draft's"""
    f, p, q = _freq(m, 1)
    gap = (f - p).abs().sum().item() / 2
    base = (p - q).abs().sum().item() / 2
    assert gap < 0.04, f"over 6,000 rounds the first token is {gap:.3f} away from the target distribution (draft: {base:.3f}). Common causes: resampling from p in place of the residual, or accepting whenever p > q only."


def test_exact_longer(m):
    """Still exact when more tokens are drafted"""
    f, p, _ = _freq(m, 3)
    assert (f - p).abs().sum() / 2 < 0.04, "the first token depends on how many tokens were drafted after it. It must not."
