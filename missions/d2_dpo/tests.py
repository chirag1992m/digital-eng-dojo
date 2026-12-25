import math

import torch


def test_logprobs(m):
    """Log-probs line up with the next token"""
    lg, y = torch.randn(2, 6, 8), torch.randint(8, (2, 6))
    got = m.compute_logprobs(lg, y, torch.ones(2, 6))
    want = torch.stack([sum(lg[b, t].log_softmax(-1)[y[b, t + 1]] for t in range(5)) for b in range(2)])
    assert got.shape == (2,), f"expected one number per sequence, got shape {tuple(got.shape)}"
    assert torch.allclose(got, want, atol=1e-4), f"expected {want.tolist()}, got {got.tolist()}. logits[:, t] scores labels[:, t + 1], and this version sums."


def test_mask(m):
    """The prompt does not count, the first answer token does"""
    lg, y = torch.randn(1, 6, 8), torch.randint(8, (1, 6))
    mask = torch.tensor([[0, 0, 0, 1, 1, 0.]])
    want = sum(lg[0, t].log_softmax(-1)[y[0, t + 1]] for t in (2, 3))
    got = m.compute_logprobs(lg, y, mask)[0]
    assert abs(got - want) < 1e-4, "mask positions 3 and 4 are scored by logits 2 and 3. Shift the mask together with the labels."


def test_start(m):
    """If policy equals reference, the loss is log 2 whatever beta is"""
    c, r = torch.tensor([-10., -12.]), torch.tensor([-30., -5.])
    for beta in (0.05, 1.0):
        l, a, b = m.compute_dpo_loss(c, r, c, r, beta)
        assert abs(l.item() - math.log(2)) < 1e-5, f"loss is {l.item():.4f}, expected 0.6931. The reference log-ratio must cancel the policy's."
        assert a == 0 and b == 0, "implicit rewards should be 0 at the start"


def test_gradient(m):
    """Descending the loss raises chosen and lowers rejected, less so for settled pairs"""
    c, r = torch.zeros(2, requires_grad=True), torch.zeros(2, requires_grad=True)
    ref_c, ref_r = torch.tensor([0., -40.]), torch.tensor([0., 40.])
    m.compute_dpo_loss(c, r, ref_c, ref_r, 0.5)[0].backward()
    assert c.grad[0] < 0 < r.grad[0], "direction is wrong: check the order chosen minus rejected"
    assert c.grad[1].abs() < 1e-6 * c.grad[0].abs() + 1e-6, "pair 2 already prefers chosen far more than the reference does, so it should have almost no gradient. Is the reference subtracted with the right sign?"


def test_rewards(m):
    """Implicit rewards are policy minus reference, without gradient"""
    c = torch.tensor([-8., -6.], requires_grad=True)
    _, a, b = m.compute_dpo_loss(c, torch.tensor([-9., -9.]), torch.tensor([-10., -10.]), torch.tensor([-5., -5.]))
    assert abs(a.item() - 3) < 1e-5 and abs(b.item() + 4) < 1e-5, f"expected 3 and -4, got {float(a)} and {float(b)}"
    assert not a.requires_grad, "detach the rewards, they are only for monitoring"
