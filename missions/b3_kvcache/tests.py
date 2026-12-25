import torch
from lab.gpt import GPT

B, T, D, H = 2, 9, 32, 4


def make(m):
    return m.MultiHeadAttention(D, D, 32, H).eval()


def test_steps(m):
    """Prompt, then one token at a time, equals one full pass"""
    a, x = make(m), torch.randn(B, T, D)
    full = a(x)
    a.reset_cache()
    out = torch.cat([a(x[:, :5], use_cache=True)] + [a(x[:, t:t + 1], use_cache=True) for t in range(5, T)], 1)
    d = (out - full).abs().amax((0, 2))
    assert d.max() < 1e-5, f"first difference at position {int((d > 1e-5).nonzero()[0])}. The prompt was positions 0-4."


def test_chunks(m):
    """A chunk of several tokens cannot see its own future"""
    a, x = make(m), torch.randn(B, T, D)
    full = a(x)
    a.reset_cache()
    out = torch.cat([a(x[:, :4], use_cache=True), a(x[:, 4:], use_cache=True)], 1)
    assert (out - full).abs().max() < 1e-5, "feeding 4 tokens and then 5 differs from feeding 9. The mask rows must start at the cached length."


def test_reset(m):
    """reset_cache starts a clean conversation"""
    a, x = make(m), torch.randn(B, T, D)
    a(x, use_cache=True)
    a.reset_cache()
    assert (a(x, use_cache=True) - a(x)).abs().max() < 1e-5, "the second conversation still sees the first"


class Counter(torch.nn.Module):
    """Records how many tokens each call receives."""

    def __init__(self, model):
        super().__init__()
        self.model, self.calls = model, []

    def forward(self, idx, use_cache=False):
        self.calls.append((idx.shape[1], use_cache))
        return self.model(idx, use_cache)

    def reset_cache(self):
        self.model.reset_cache()


def test_generate(m):
    """generate returns the same tokens as recomputing everything"""
    g = GPT(20, D, 2, H, 32, attn=lambda i: m.MultiHeadAttention(D, D, 32, H)).eval()
    idx = torch.randint(20, (B, 5))
    want = idx
    with torch.no_grad():
        for _ in range(8):
            want = torch.cat([want, g(want)[:, -1].argmax(-1, keepdim=True)], 1)
    got = m.generate(g, idx, 8)
    assert got.shape == want.shape, f"got {tuple(got.shape)}, expected {tuple(want.shape)}"
    assert torch.equal(got, want), "the tokens differ from decoding without a cache"


def test_work(m):
    """generate feeds one token per step after the prompt"""
    g = Counter(GPT(20, D, 1, H, 32, attn=lambda i: m.MultiHeadAttention(D, D, 32, H)).eval())
    m.generate(g, torch.randint(20, (1, 5)), 6)
    n = [c[0] for c in g.calls]
    assert n[0] == 5 and all(k == 1 for k in n[1:]) and len(n) <= 7, f"tokens fed per call: {n}. Expected 5, then 1 each time."
