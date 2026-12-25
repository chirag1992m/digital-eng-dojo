import math
import torch
import torch.nn.functional as F
from lab.harness import Lab
from lab.race import MAX_CACHE, MAX_PARAMS, cache_bytes, cache_error, future_leak
from lab.stories import VOCAB

parts = lambda mission: Lab().load(mission)[0]


def make(m):
    torch.manual_seed(0)
    return m.build(VOCAB, parts)


def test_size(m):
    """At most 2,000,000 parameters"""
    n = sum(p.numel() for p in make(m).parameters())
    assert n <= MAX_PARAMS, f"{n:,} parameters. The limit counts all of them, active or not."


def test_causal(m):
    """No position sees the future"""
    d = future_leak(make(m), VOCAB)
    assert d < 1e-4, f"earlier logits moved by {d:.4f} when only the last token changed"


def test_cache(m):
    """Cached decoding gives the same logits as a full pass"""
    d = cache_error(make(m), VOCAB)
    assert d < 1e-3, f"logits differ by {d:.4f}. With RoPE, check the position offset."


def test_cache_size(m):
    """At most 1024 bytes of cache per token (128 tokens, bf16)"""
    c = cache_bytes(make(m), VOCAB)
    assert 0 < c <= MAX_CACHE, f"{c:.0f} bytes per token" + (". No cache found: keep it in tensor attributes of your modules." if c == 0 else "")


def test_optimizers(m):
    """The optimizers own every parameter exactly once"""
    model = make(m)
    own = [id(p) for o in m.optimizers(model, parts) for g in o.param_groups for p in g["params"]]
    need = {id(p) for p in model.parameters()}
    assert len(own) == len(set(own)), "a parameter is in two groups"
    assert set(own) == need, f"{len(need - set(own))} parameter tensors have no optimizer"


def test_schedule(m):
    """lr_scale is finite, never negative, and ends lower than its peak"""
    v = [m.lr_scale(i / 100) for i in range(101)]
    assert all(math.isfinite(x) and x >= 0 for x in v), "got a negative or non-finite factor"
    assert v[-1] < 0.5 * max(v), "with a fixed time budget, the last steps should be small ones"


def test_learns(m):
    """Thirty steps on one batch bring the loss down"""
    model = make(m)
    opts, x = m.optimizers(model, parts), torch.randint(VOCAB, (4, 33))
    first = None
    for _ in range(30):
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        first = first or loss.item()
        for o in opts:
            o.zero_grad()
        loss.backward()
        for o in opts:
            o.step()
    assert loss.item() < first - 0.5, f"loss went from {first:.2f} to {loss.item():.2f}"
