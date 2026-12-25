import torch
import torch.nn.functional as F

B, T, D, H = 2, 7, 32, 4


def make(m, heads=H):
    return m.MultiHeadAttention(D, D, 16, heads).eval()


def test_shape(m):
    """Output has shape (batch, tokens, d_out)"""
    y = make(m)(torch.randn(B, T, D))
    assert y is not None and y.shape == (B, T, D), f"got {None if y is None else tuple(y.shape)}, expected {(B, T, D)}"


def test_causal(m):
    """Changing a later token never changes an earlier output"""
    a, x = make(m), torch.randn(B, T, D)
    y = a(x)
    for t in range(1, T):
        z = x.clone()
        z[:, t:] += torch.randn(B, T - t, D)
        d = (a(z)[:, :t] - y[:, :t]).abs().max().item()
        assert d < 1e-5, f"output at position {t - 1} moved by {d:.3f} when only tokens {t} and later changed. The mask leaks."


def test_uses_past(m):
    """The last token really reads the earlier ones"""
    a, x = make(m), torch.randn(B, T, D)
    z = x.clone()
    z[:, 0] += 5
    assert (a(z)[:, -1] - a(x)[:, -1]).abs().max() > 1e-4, "changing the first token had no effect on the last output. Is the mask upside down?"


def test_matches_reference(m):
    """Matches PyTorch's scaled_dot_product_attention for 1, 4 and 8 heads"""
    for h in (1, 4, 8):
        a, x = make(m, h), torch.randn(B, T, D)
        s = lambda p: p(x).view(B, T, h, D // h).transpose(1, 2)
        ref = F.scaled_dot_product_attention(s(a.W_query), s(a.W_key), s(a.W_value), is_causal=True)
        ref = a.out_proj(ref.transpose(1, 2).reshape(B, T, D))
        d = (a(x) - ref).abs().max().item()
        assert d < 1e-4, f"with {h} heads the output is off by {d:.4f}. Check the scale (head_dim ** 0.5) and the order of transpose and reshape."
