import torch
import torch.nn as nn


def test_rms(m):
    """RMSNorm gives unit root mean square and keeps the mean"""
    x = torch.randn(4, 5, 32) * 7 + 3
    y = m.RMSNorm(32)(x)
    r = y.pow(2).mean(-1).sqrt()
    assert torch.allclose(r, torch.ones_like(r), atol=1e-3), f"root mean square is {r.mean():.3f}, expected 1"
    assert y.mean() > 0.2, "the mean was removed. That is LayerNorm. RMSNorm only rescales."


def test_rms_dtype(m):
    """RMSNorm survives large values in half precision"""
    x = torch.full((1, 8), 400.0, dtype=torch.float16)
    y = m.RMSNorm(8)(x)
    assert y.dtype == torch.float16, f"returned {y.dtype}, expected the input's float16"
    assert torch.isfinite(y).all() and abs(y[0, 0].item() - 1) < 0.01, "400² overflows float16. Square in float32."


def test_swiglu(m):
    """SwiGLU gates fc2 with SiLU(fc1)"""
    f, x = m.FeedForward(16, 24), torch.randn(3, 16)
    assert all(l.bias is None for l in (f.fc1, f.fc2, f.fc3)), "no biases, please"
    a, b = x @ f.fc1.weight.T, x @ f.fc2.weight.T
    want = (torch.sigmoid(a) * a * b) @ f.fc3.weight.T
    assert torch.allclose(f(x), want, atol=1e-5), "output differs. SiLU goes on fc1 only, and the branches are multiplied, not added."


def test_qk_bounded(m):
    """With QK-Norm, attention logits stay bounded however large the input"""
    a, x = m.Attention(32, 4), torch.randn(2, 6, 32)
    a.W_query.weight.data *= 100
    a.W_key.weight.data *= 100
    q, k = a.qk(x)
    top = (q @ k.transpose(2, 3) / 8**0.5).abs().max().item()
    assert top <= 8**0.5 + 1e-3, f"largest logit is {top:.1f}. After norm over head_dim=8 it cannot exceed sqrt(8) = 2.83."
    assert not hasattr(a, "v_norm"), "leave the values alone"


def test_qk_per_head(m):
    """QK-Norm works per head, and can be switched off"""
    a = m.Attention(32, 4)
    assert a.q_norm.scale.shape == (8,), f"q_norm has {a.q_norm.scale.numel()} scales, expected head_dim = 8. Normalise after splitting into heads."
    assert a.q_norm is not a.k_norm, "queries and keys need their own scales"
    b, x = m.Attention(32, 4, qk_norm=False), torch.randn(1, 3, 32)
    assert torch.allclose(b.qk(x)[0], b.split(b.W_query(x))), "qk_norm=False should leave the queries unchanged"
