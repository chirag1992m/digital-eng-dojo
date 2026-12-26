import torch


def test_groups(m):
    """Advantages compare a rollout with its own group only"""
    r = torch.tensor([1., 0., 0., 0., 5., 4., 4., 4.])
    a = m.group_advantages(r, 4)
    assert a is not None and a.shape == r.shape, f"expected shape {tuple(r.shape)}"
    assert torch.allclose(a[:4], a[4:], atol=1e-3), "both groups have the same spread, so they should get the same advantages. Are you using the mean of the whole batch, or the wrong reshape?"
    assert abs(a[0].item() - 1.5) < 0.01, f"first advantage is {a[0]:.3f}, expected 1.5 ((1 - 0.25) / 0.5, unbiased std)"


def test_equal_group(m):
    """A group with equal rewards teaches nothing"""
    a = m.group_advantages(torch.tensor([1., 1., 1., 1., 0., 1., 0., 1.]), 4)
    assert torch.isfinite(a).all(), "NaN: std is 0 when all rewards agree. Add 1e-4."
    assert a[:4].abs().max() < 1e-6, "all four rollouts were right, so nobody beat the average"


def test_logprobs(m):
    """Position t predicts token t + 1"""
    lg, tok = torch.randn(2, 6, 9), torch.randint(9, (2, 6))
    got = m.token_logprobs(lg, tok)
    assert got.shape == (2, 5), f"got {tuple(got.shape)}, expected (2, 5)"
    want = torch.stack([torch.stack([lg[b, t].log_softmax(-1)[tok[b, t + 1]] for t in range(5)]) for b in range(2)])
    assert torch.allclose(got, want, atol=1e-5), "values are off. logits[:, t] must be paired with tokens[:, t + 1]."


def _loss(m, adv=(1., -1.), shift=0.0, clip=0.2):
    torch.manual_seed(1)
    old = -torch.rand(2, 5)
    lp = (old + shift).clone().requires_grad_()
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 1, 1, 0.]])
    l = m.grpo_loss(lp, old, torch.tensor(adv), mask, clip)
    l.backward()
    return l, lp.grad


def test_direction(m):
    """Descending the loss raises good rollouts and lowers bad ones"""
    _, g = _loss(m)
    assert (g[0, 2:] < 0).all(), "the log-probs of the above-average rollout should go up. Check the sign."
    assert (g[1, 2:4] > 0).all(), "the log-probs of the below-average rollout should go down"


def test_mask(m):
    """Prompt and padding tokens get no gradient, and the mean is over generated tokens"""
    l, g = _loss(m, adv=(1., 1.))
    assert g[:, :2].abs().max() == 0 and g[1, 4] == 0, "tokens with gen_mask 0 receive gradient. The model did not choose those."
    assert abs(l.item() + 1) < 1e-4, f"with ratio 1 and advantage 1 the loss is -1, got {l.item():.3f}. Divide by gen_mask.sum()."


def test_clip(m):
    """Once the ratio leaves the clip range in the good direction, the push stops"""
    _, g = _loss(m, adv=(1., 1.), shift=0.5)
    assert g.abs().max() < 1e-6, "ratio is 1.65 and advantage positive: min(ratio * A, clipped * A) is the clipped branch, which has no gradient"
    _, g = _loss(m, adv=(-1., -1.), shift=0.5)
    assert g.abs().max() > 0, "ratio is 1.65 and advantage negative: this must still be pushed down. Use the minimum of both terms, not just the clamp."
