import torch

B, T, D, H, W = 2, 12, 32, 4, 4


def make(m, window=W):
    return m.SlidingWindowAttention(D, D, H, window).eval()


def reach(a, x, src, use_cache=False):
    """Which outputs move when token `src` changes?"""
    z = x.clone()
    z[:, src] += 3
    return [t for t in range(x.shape[1]) if (a(z)[:, t] - a(x)[:, t]).abs().max() > 1e-5]


def test_window(m):
    """A token reaches exactly the next window-1 positions"""
    a, x = make(m), torch.randn(B, T, D)
    got, want = reach(a, x, 3), list(range(3, 3 + W))
    assert got == want, f"with window {W}, token 3 should influence positions {want}, but it influences {got}"


def test_global(m):
    """window=None is ordinary causal attention"""
    a, x = make(m, None), torch.randn(B, T, D)
    got = reach(a, x, 3)
    assert got == list(range(3, T)), f"without a window, token 3 should influence {list(range(3, T))}, got {got}"


def test_cache_matches(m):
    """Cached decoding equals the full pass, for several window sizes and chunk sizes"""
    for w in (1, 2, W, None):
        a, x = make(m, w), torch.randn(B, T, D)
        full = a(x)
        for first in (1, 7):
            a.reset_cache()
            out = [a(x[:, :first], use_cache=True)] + [a(x[:, t:t + 1], use_cache=True) for t in range(first, T)]
            d = (torch.cat(out, 1) - full).abs().max().item()
            assert d < 1e-4, f"window {w}, prompt of {first}: outputs differ by {d:.3f}. Did you trim too much, or build the mask from absolute positions?"


def test_cache_bounded(m):
    """The stored cache stops at window-1 tokens"""
    a, x = make(m), torch.randn(B, T, D)
    a.reset_cache()
    a(x, use_cache=True)
    assert a.cache_k is not None, "cache_k is empty after a call with use_cache=True"
    n = a.cache_k.shape[2]
    assert n == W - 1, f"after {T} tokens the cache holds {n}, expected {W - 1}. The next token brings itself."


def test_pattern(m):
    """is_global gives the Gemma 3 pattern"""
    got = [bool(m.is_global(i, 5)) for i in range(12)]
    assert got == [i in (5, 11) for i in range(12)], f"5:1 over 12 layers should make layers 5 and 11 global, got {[i for i, g in enumerate(got) if g]}"
    assert all(m.is_global(i, 0) for i in range(3)), "0 local layers per global one means every layer is global"
