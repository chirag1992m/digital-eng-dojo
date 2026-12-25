import torch


def test_groups(m):
    """Advantages compare a rollout with its own group"""
    a = m.group_advantages(torch.tensor([1., 0., 0., 0., 5., 4., 4., 4.]), 4)
    assert torch.allclose(a[:4], a[4:], atol=1e-3), "both groups have the same spread and should get the same advantages"


def test_logprob_matches_sampling(m):
    """The log-prob of a sampled token is the one it was sampled with"""
    lg, tok = torch.randn(3, 7, 11), torch.randint(11, (3, 7))
    got = m.token_logprobs(lg, tok)
    assert got.shape == (3, 6), f"got {tuple(got.shape)}, expected (3, 6)"
    want = torch.stack([torch.stack([lg[b, t - 1].log_softmax(-1)[tok[b, t]] for t in range(1, 7)]) for b in range(3)])
    assert torch.allclose(got, want, atol=1e-5), "token t was sampled from the logits at t - 1, but its log-prob is read somewhere else"


def _grad(m, adv, mask):
    old = -torch.rand(2, 6)
    lp = old.clone().requires_grad_()
    l = m.grpo_loss(lp, old, torch.tensor(adv), mask)
    l.backward()
    return l.item(), lp.grad


def test_sign(m):
    """Good rollouts are pushed up, bad ones down"""
    _, g = _grad(m, (1., -1.), torch.ones(2, 6))
    assert (g[0] < 0).all() and (g[1] > 0).all(), "wrong direction"


def test_only_generated(m):
    """Tokens the model did not generate have no influence"""
    mask = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 0, 0.]])
    l, g = _grad(m, (1., 1.), mask)
    assert g[mask == 0].abs().max() == 0, "prompt or padding positions receive gradient"
    assert abs(l + 1) < 1e-4, f"with ratio 1 and advantage 1 the loss should be -1 for any mask, got {l:.3f}. Check the divisor."
