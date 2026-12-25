import torch
import torch.nn.functional as F

CFG = dict(vocab_size=97, emb_dim=32, n_layers=2, n_heads=4, n_kv_groups=2, head_dim=16, hidden_dim=48, rope_base=10_000.0)


def reference(a, x, base):
    """One token at a time with complex rotations. Slow, and independent of the usual code."""
    b, t, _ = x.shape
    H, G, D = a.num_heads, a.num_kv_groups, a.head_dim
    q = a.q_norm(a.W_query(x).view(b, t, H, D))
    k = a.k_norm(a.W_key(x).view(b, t, G, D))
    v = a.W_value(x).view(b, t, G, D)
    inv = base ** (-torch.arange(0, D, 2).float() / D)
    rot = torch.polar(torch.ones(t, D // 2), torch.arange(t).float()[:, None] * inv)
    cx = lambda z: torch.complex(z[..., :D // 2], z[..., D // 2:]) * rot[None, :, None]
    q, k = cx(q), cx(k)
    out = torch.zeros(b, t, H, D)
    for i in range(t):
        for h in range(H):
            g = h // (H // G)
            s = (q[:, i, h].conj()[:, None] * k[:, :i + 1, g]).real.sum(-1) / D**0.5
            out[:, i, h] = (s.softmax(-1)[..., None] * v[:, :i + 1, g]).sum(1)
    return a.out_proj(out.reshape(b, t, H * D))


def setup(m):
    torch.manual_seed(1)
    net = m.Qwen3(CFG).eval()
    for b in net.blocks:                       # so that a missing QK-Norm shows
        torch.nn.init.uniform_(b.att.q_norm.scale, 0.5, 1.5)
        torch.nn.init.uniform_(b.att.k_norm.scale, 0.5, 1.5)
    return net


def test_attention(m):
    """Attention matches a slow, independent reference"""
    a = setup(m).blocks[0].att
    x = torch.randn(2, 6, 32)
    cos, sin = m.rope_params(16, 10_000.0, 32)
    y = a(x, cos, sin)
    assert y.shape == x.shape, f"shape {tuple(y.shape)}. Merge with num_heads * head_dim = {4 * 16}, not emb_dim"
    d = (y - reference(a, x, 10_000.0)).abs().max().item()
    assert d < 1e-4, f"off by {d:.3f}. Check: norm before RoPE, no RoPE on the values, repeat_interleave for the groups, scale by head_dim"


def test_cache(m):
    """Cached generation equals a full forward pass"""
    net, idx = setup(m), torch.randint(97, (1, 12))
    full = net(idx)
    net.reset_cache()
    out = torch.cat([net(idx[:, :5], use_cache=True)] + [net(idx[:, i:i + 1], use_cache=True) for i in range(5, 12)], 1)
    d = (full - out).abs().amax(dim=(0, 2))
    bad = (d > 1e-3).nonzero().flatten().tolist()
    assert not bad, f"first difference at position {bad[0]}. The prefill had 5 tokens, so {'the RoPE offset is the usual suspect' if bad[0] >= 5 else 'the prefill itself is wrong'}"


def test_cache_shape(m):
    """The cache holds KV groups, not expanded heads"""
    net = setup(m)
    net.reset_cache()
    net(torch.randint(97, (1, 7)), use_cache=True)
    c = net.blocks[0].att.cache
    assert c is not None, "self.cache is still None after use_cache=True"
    assert tuple(c[0].shape) == (1, 2, 7, 16), f"cached keys have shape {tuple(c[0].shape)}, expected (1, 2, 7, 16)"


def test_names(m):
    """Every parameter except the tied head is mapped, once"""
    net, nm = setup(m), m.name_map(2)
    want = {n for n, _ in net.named_parameters()}
    miss, extra = sorted(want - set(nm)), sorted(set(nm) - want)
    assert not miss, f"{len(miss)} parameters have no source, for example {miss[0]}"
    assert not extra, f"unknown parameter {extra[0]}"
    assert len(set(nm.values())) == len(nm), "two of your parameters read the same tensor"


def test_swiglu_names(m):
    """gate_proj is the SiLU branch"""
    nm = m.name_map(1)
    f, x = m.FeedForward(CFG), torch.randn(1, 3, 32)
    assert torch.allclose(f(x), f.fc3(F.silu(f.fc1(x)) * f.fc2(x)), atol=1e-5), "FeedForward was changed"
    assert "gate_proj" in nm.get("blocks.0.ff.fc1.weight", ""), "fc1 goes through SiLU, so it has to load gate_proj. Swapped, the shapes still fit and the text turns to mush"
