import torch
import torch.nn.functional as F

B, T, D, H = 2, 10, 32, 4


def test_index_score(m):
    """The indexer score matches the formula"""
    a, x = m.LightningIndexer(D, 3, 8), torch.randn(B, T, D)
    s = a(x)
    assert s is not None and s.shape == (B, T, T), f"got {None if s is None else tuple(s.shape)}, expected {(B, T, T)}"
    q, k, w = a.W_q(x).view(B, T, 3, 8), a.W_k(x), a.W_w(x)
    ref = sum(w[..., h, None] / 3**0.5 * F.relu(q[:, :, h] @ k.transpose(1, 2) / 8**0.5) for h in range(3))
    d = (s - ref).abs().max().item()
    assert d < 1e-4, f"off by {d:.4f}. ReLU comes before the sum over index heads; the scales are sqrt(index_dim) and sqrt(index_heads)."


def test_mask_topk(m):
    """Each token keeps its k best past tokens"""
    s = torch.randn(B, T, T)
    M = m.topk_mask(s, 3)
    for t in range(3, T):
        want = set(s[0, t, :t + 1].topk(3).indices.tolist())
        got = set(M[0, t].nonzero().flatten().tolist())
        assert got == want, f"token {t} should keep {sorted(want)}, got {sorted(got)}"


def test_mask_causal(m):
    """Early tokens never pick a future one"""
    M = m.topk_mask(torch.randn(B, T, T), 6)
    bad = (M & torch.ones(T, T).triu(1).bool()).nonzero()
    assert len(bad) == 0, f"token {bad[0][1].item()} attends to token {bad[0][2].item()}, which is in the future. topk returned -inf entries because fewer than k candidates existed."


def test_loss_value(m):
    """The index loss is the KL divergence: 0 for a perfect copy, positive otherwise"""
    allowed = torch.ones(T, T).tril().bool()[None].expand(B, T, T)
    s = torch.randn(B, T, T)
    p = s.masked_fill(~allowed, -1e9).softmax(-1)
    w = p[:, None].expand(B, H, T, T)
    z = m.SparseAttention.index_loss(s, w, allowed)
    assert z is not None, "index_loss returns None"
    assert abs(float(z)) < 1e-3, f"identical distributions should give 0, got {float(z):.4f}"
    s2 = torch.randn(B, T, T)
    q = s2.masked_fill(~allowed, -1e9).log_softmax(-1)
    ref = (p * (p.clamp_min(1e-9).log() - q)).sum(-1).mean()
    got = m.SparseAttention.index_loss(s2, w, allowed)
    assert torch.allclose(got, ref, atol=1e-3), f"got {float(got):.4f}, expected {float(ref):.4f}. The target is the attention, averaged over heads; sum over tokens, then average."


def test_gradient_paths(m):
    """The index loss trains the indexer and nothing else"""
    a = m.SparseAttention(D, D, H)
    x = torch.randn(B, T, D, requires_grad=True)
    a(x)
    a.aux_loss.backward()
    assert a.indexer.W_q.weight.grad is not None and a.indexer.W_q.weight.grad.abs().sum() > 0, "no gradient reaches the indexer"
    for n in ("W_query", "W_key", "W_value"):
        g = getattr(a, n).weight.grad
        assert g is None or g.abs().sum() == 0, f"the index loss changes {n}. Detach the target, or the attention learns to please the indexer."
    assert x.grad is None or x.grad.abs().sum() == 0, "the index loss reaches the layers below"
