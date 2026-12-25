import torch

D, H, T = 32, 4, 10


def make(m):
    return m.CachedRopeAttention(D, H, 64).eval()


def test_full_pass(m):
    """The uncached path is unchanged and causal"""
    a, x = make(m), torch.randn(1, T, D)
    z = x.clone()
    z[:, 6:] = 0
    assert (a(x)[:, :6] - a(z)[:, :6]).abs().max() < 1e-5, "the plain forward pass leaks the future now"


def test_decode(m):
    """Token-by-token decoding equals the full pass"""
    a, x = make(m), torch.randn(1, T, D)
    full = a(x)
    a.reset_cache()
    out = torch.cat([a(x[:, :4], use_cache=True)] + [a(x[:, t:t + 1], use_cache=True) for t in range(4, T)], 1)
    d = (out - full).abs().amax((0, 2))
    assert d.max() < 1e-5, f"the prompt (positions 0-3) is right, the first wrong output is at position {int((d > 1e-5).nonzero()[0])}. What does a new token believe its position is?"


def test_chunk(m):
    """A second chunk of several tokens equals the full pass"""
    a, x = make(m), torch.randn(1, T, D)
    full = a(x)
    a.reset_cache()
    out = torch.cat([a(x[:, :4], use_cache=True), a(x[:, 4:], use_cache=True)], 1)
    d = (out - full).abs().amax((0, 2))
    assert d.max() < 1e-5, f"with chunks of 4 and 6 tokens, position {int((d > 1e-5).nonzero()[0])} differs. Inside the second chunk, who may see whom?"


def test_second_chat(m):
    """A second conversation after reset_cache equals the first"""
    a, x = make(m), torch.randn(1, T, D)
    a.reset_cache()
    one = a(x, use_cache=True)
    a.reset_cache()
    two = a(x, use_cache=True)
    assert (one - two).abs().max() < 1e-5, "the same prompt gives a different answer after reset_cache. Something survives the reset."
    b = make(m)
    b.load_state_dict(a.state_dict())
    assert (b(x) - two).abs().max() < 1e-5, "after a reset, the prompt no longer matches the uncached pass"
