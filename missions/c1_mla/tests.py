import torch

B, T, D, H, C = 2, 9, 64, 8, 12


def make(m):
    return m.MultiHeadLatentAttention(D, D, H, C).eval()


def test_shape(m):
    """Output keeps the shape"""
    y = make(m)(torch.randn(B, T, D))
    assert y is not None and y.shape == (B, T, D), f"got {None if y is None else tuple(y.shape)}, expected {(B, T, D)}"


def test_formula(m):
    """Matches attention written out by hand on the up-projected latent"""
    a, x = make(m), torch.randn(B, T, D)
    c = a.W_DKV(x)
    s = lambda z: z.view(B, T, H, D // H).transpose(1, 2)
    q, k, v = s(a.W_query(x)), s(a.W_UK(c)), s(a.W_UV(c))
    w = (q @ k.transpose(2, 3) / (D // H) ** 0.5).masked_fill(torch.ones(T, T).triu(1).bool(), -torch.inf).softmax(-1)
    ref = a.out_proj((w @ v).transpose(1, 2).reshape(B, T, D))
    d = (a(x) - ref).abs().max().item()
    assert d < 1e-4, f"off by {d:.4f}. Keys come from W_UK(latent), values from W_UV(latent), both split into heads."


def test_cache_matches(m):
    """Token-by-token with the cache equals one full forward pass"""
    a, x = make(m), torch.randn(B, T, D)
    full = a(x)
    a.reset_cache()
    step = torch.cat([a(x[:, :4], use_cache=True)] + [a(x[:, t:t + 1], use_cache=True) for t in range(4, T)], 1)
    d = (full - step).abs().max().item()
    assert d < 1e-4, f"cached and uncached outputs differ by {d:.4f}. Are keys and values rebuilt for all cached tokens?"


def test_cache_size(m):
    """The cache is the latent, not keys and values"""
    a = make(m)
    a.reset_cache()
    a(torch.randn(B, T, D), use_cache=True)
    assert a.cache_c is not None, "cache_c is empty after a call with use_cache=True"
    assert tuple(a.cache_c.shape) == (B, T, C), f"cache_c is {tuple(a.cache_c.shape)}, expected {(B, T, C)}. Cache before the up-projection."
    a.reset_cache()
    assert a.cache_c is None, "reset_cache() must empty the cache"


def test_v3(m):
    """The DeepSeek V3 formula gives 68.6 KiB per token"""
    kib = m.v3_cache_bytes(61, 512, 64, 2)
    assert kib is not None, "v3_cache_bytes returns None"
    kib /= 1024
    assert abs(kib - 68.625) < 0.01, f"got {kib:.1f} KiB for 61 layers, a 512-dim latent and a 64-dim RoPE key. The gallery lists 68.6."
