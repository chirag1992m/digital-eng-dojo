import torch
from lab.cached import CachedAttention
from lab.gpt import GPT


def _tiny_pair(seed=0):
    torch.manual_seed(seed)
    t = GPT(24, 64, 2, 4, 256, attn=lambda i: CachedAttention(64, 4, 256)).eval()
    torch.manual_seed(seed + 1)
    d = GPT(24, 32, 1, 4, 256, attn=lambda i: CachedAttention(32, 4, 256)).eval()
    return t, d


def test_accepts_matching_draft(m):
    """When draft matches target, all k tokens survive plus one bonus token"""
    p = torch.tensor([[0.1, 0.7, 0.2], [0.6, 0.2, 0.2], [0.2, 0.3, 0.5]])
    out = m.verify([1, 0], p[:2], p, generator=torch.Generator().manual_seed(0))
    assert len(out) == 3 and out[:2] == [1, 0], f"got {out}"


def test_exact_target_distribution(m):
    """Rejection resampling matches the exact target distribution (residual, not p)"""
    p = torch.tensor([0.45, 0.25, 0.15, 0.10, 0.05])
    q = torch.tensor([0.10, 0.15, 0.10, 0.45, 0.20])
    counts = torch.zeros(5)
    g = torch.Generator().manual_seed(42)
    N = 20_000
    toks = torch.multinomial(q, N, replacement=True, generator=g).tolist()
    p2, q1 = torch.stack([p, p]), q[None]
    for tok in toks:
        out = m.verify([tok], q1, p2, generator=g)
        counts[out[0]] += 1
    emp = counts / N
    err = (emp - p).abs().max().item()
    assert err < 0.02, f"empirical distribution {emp.tolist()} deviates from target {p.tolist()} by {err:.3f} (check rejection resampling)"


def test_cache_length_after_rejections(m):
    """After speculative generation, target.current_pos equals len(seq) - 1"""
    target, draft = _tiny_pair()
    start = torch.randint(24, (1, 8))
    seq = m.speculative_generate(target, draft, start, 24, 1.0, 4, torch.Generator().manual_seed(0), torch.Generator().manual_seed(0))
    want = len(seq) - 1
    assert target.current_pos == want, f"target.current_pos is {target.current_pos}, expected {want} (rejected draft tokens were not rolled back)"
    assert target.blocks[0].att.n == want, f"attention cache length is {target.blocks[0].att.n}, expected {want}"


def test_cached_logits_match_full_pass(m):
    """Next-token logits from target's KV cache match a fresh uncached forward pass"""
    target, draft = _tiny_pair()
    start = torch.randint(24, (1, 8))
    seq = m.speculative_generate(target, draft, start, 24, 1.0, 4, torch.Generator().manual_seed(1), torch.Generator().manual_seed(1))
    x = torch.tensor([seq])
    with torch.inference_mode():
        cached_next = target(x[:, -1:], use_cache=True)[:, -1]
        full_next = target(x, use_cache=False)[:, -1]
    diff = (cached_next - full_next).abs().max().item()
    assert diff < 1e-4, f"cached logits differ from a fresh full pass by {diff:.4f}"
