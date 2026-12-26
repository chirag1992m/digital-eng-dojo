import torch
import torch.nn as nn


def sv(X):
    return torch.linalg.svdvals(X)


def test_orthogonal(m):
    """newton_schulz pushes all singular values close to 1"""
    X = m.newton_schulz(torch.randn(32, 48) * 7)
    assert X is not None and X.shape == (32, 48), "wrong shape"
    s = sv(X)
    assert s.min() > 0.4 and s.max() < 1.4, f"singular values go from {s.min():.2f} to {s.max():.2f}. If they explode, normalise the input first. If they are tiny, iterate more often."


def test_direction(m):
    """The result keeps the singular vectors of the input"""
    G = torch.randn(24, 24)
    U, _, V = torch.linalg.svd(G)
    d = (U.T @ m.newton_schulz(G) @ V.T)
    off = (d - torch.diag(torch.diagonal(d))).abs().max().item()
    assert off < 1e-3, f"the update rotated away from the gradient (off-diagonal {off:.3f}). Check the order of the products."


def test_tall(m):
    """A tall matrix gives the transpose of the wide case"""
    G = torch.randn(48, 16)
    a, b = m.newton_schulz(G), m.newton_schulz(G.T).T
    assert a.shape == G.shape, f"got {tuple(a.shape)}, expected {tuple(G.shape)}. Transpose back at the end."
    assert (a - b).abs().max() < 1e-4, "tall and wide inputs disagree"


def test_step(m):
    """Three steps match the reference update (torch.optim.Muon where available)"""
    p = nn.Parameter(torch.randn(20, 12))
    q = nn.Parameter(p.detach().clone())
    mine = m.Muon([p], lr=0.02, momentum=0.9, weight_decay=0.1)
    ref = torch.optim.Muon([q], lr=0.02, momentum=0.9, weight_decay=0.1, nesterov=True) if hasattr(torch.optim, "Muon") else None
    buf, w = torch.zeros_like(p), p.detach().clone()
    for _ in range(3):
        g = torch.randn(20, 12)
        p.grad, q.grad = g.clone(), g.clone()
        mine.step()
        if ref:
            ref.step()
        buf = 0.9 * buf + 0.1 * g
        w = w * (1 - 0.02 * 0.1) - 0.02 * (20 / 12) ** 0.5 * m.newton_schulz(0.1 * g + 0.9 * buf)
    want = q.detach() if ref else w
    d = (p.detach() - want).abs().max().item()
    # PyTorch iterates in bfloat16, so allow for its rounding
    assert d < 2e-3, f"weights differ by {d:.4f}. Check Nesterov momentum, decoupled weight decay and the sqrt(rows / cols) factor."


def test_split(m):
    """Only hidden matrices go to Muon"""
    from lab.gpt import GPT
    g = GPT(20, 32, 2, 4, 16)
    a, b = m.split_params(g)
    names = {id(p): n for n, p in g.named_parameters()}
    assert len(a) + len(b) == len(names), f"{len(names)} parameters, but {len(a)} + {len(b)} were assigned"
    got = {names[id(p)] for p in a}
    want = {n for n, p in g.named_parameters() if p.ndim == 2 and n.startswith("blocks")}
    assert got == want, f"wrong group: {sorted(got ^ want)[:4]}"
