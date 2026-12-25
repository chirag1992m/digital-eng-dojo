import torch

B, T, D, H = 2, 9, 64, 8


def make(m, g):
    return m.GroupedQueryAttention(D, D, H, g).eval()


def test_params(m):
    """Key and value projections shrink with the number of groups"""
    a = make(m, 2)
    assert hasattr(a, "W_key"), "self.W_key is missing"
    assert a.W_key.weight.shape == (2 * D // H, D), f"W_key.weight is {tuple(a.W_key.weight.shape)}, expected {(2 * D // H, D)}"
    assert a.W_value.weight.shape == a.W_key.weight.shape, "W_value should have the same shape as W_key"


def test_shape(m):
    """Output keeps the shape for 1, 2, 4 and 8 groups"""
    for g in (1, 2, 4, 8):
        y = make(m, g)(torch.randn(B, T, D))
        assert y.shape == (B, T, D), f"{g} groups: got {tuple(y.shape)}"


def test_grouping(m):
    """Neighbouring heads share a group (repeat_interleave, not repeat)"""
    a, x = make(m, 2), torch.randn(B, T, D)
    q = a.W_query(x).view(B, T, H, D // H).transpose(1, 2)
    k = a.W_key(x).view(B, T, 2, D // H).transpose(1, 2)
    v = a.W_value(x).view(B, T, 2, D // H).transpose(1, 2)
    out = []
    for h in range(H):
        g = h // (H // 2)
        s = (q[:, h] @ k[:, g].transpose(1, 2)) / (D // H) ** 0.5
        s = s.masked_fill(torch.ones(T, T).triu(1).bool(), -torch.inf)
        out.append(s.softmax(-1) @ v[:, g])
    ref = a.out_proj(torch.cat(out, -1))
    assert (a(x) - ref).abs().max() < 1e-4, "heads 0-3 must use group 0 and heads 4-7 group 1"


def test_cache_matches(m):
    """Token-by-token with the cache equals one full forward pass"""
    a, x = make(m, 2), torch.randn(B, T, D)
    full = a(x)
    a.reset_cache()
    step = torch.cat([a(x[:, :4], use_cache=True)] + [a(x[:, t:t + 1], use_cache=True) for t in range(4, T)], 1)
    d = (full - step).abs().max().item()
    assert d < 1e-4, f"cached and uncached outputs differ by {d:.4f}"


def test_cache_size(m):
    """The cache stores groups, not expanded heads"""
    a = make(m, 2)
    a.reset_cache()
    a(torch.randn(B, T, D), use_cache=True)
    assert a.cache_k is not None, "cache_k is empty after a call with use_cache=True"
    assert a.cache_k.shape[1] == 2, f"cache_k holds {a.cache_k.shape[1]} heads, expected 2 groups. Store it before the expansion."
