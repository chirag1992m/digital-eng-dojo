import torch
import torch.nn.functional as F

S, T = torch.randn(2, 5, 9, generator=torch.Generator().manual_seed(1)), torch.randn(2, 5, 9, generator=torch.Generator().manual_seed(2))


def test_hard(m):
    """Hard labels: plain cross-entropy per token"""
    y = torch.randint(9, (2, 5))
    want = -S.log_softmax(-1).gather(-1, y[..., None]).mean()
    assert torch.allclose(m.hard_label_loss(S, y), want, atol=1e-5), "flatten batch and time, then cross_entropy"


def test_zero(m):
    """Both KLs are 0 when student and teacher agree"""
    for f in (m.forward_kl, m.reverse_kl):
        assert f(S, S.clone()).abs() < 1e-5, f"{f.__name__}(x, x) should be 0"


def test_direction(m):
    """Forward and reverse KL are not swapped"""
    p, q = T.softmax(-1), S.softmax(-1)
    fw, rv = (p * (p / q).log()).sum(-1).mean(), (q * (q / p).log()).sum(-1).mean()
    a, b = m.forward_kl(S, T), m.reverse_kl(S, T)
    assert torch.allclose(a, fw, atol=1e-4), f"forward KL weights the log-ratio with the teacher's probabilities: expected {fw:.4f}, got {a:.4f}. Mean over tokens, sum over the vocabulary (F.kl_div with 'batchmean' divides by b only)."
    assert torch.allclose(b, rv, atol=1e-4), f"reverse KL weights the log-ratio with the student's probabilities: expected {rv:.4f}, got {b:.4f}"


def test_temperature(m):
    """Temperature softens both sides, and T squared keeps the gradient size"""
    want = F.kl_div((S / 3).log_softmax(-1), (T / 3).softmax(-1), reduction="sum") / 10 * 9
    got = m.forward_kl(S, T, 3.0)
    assert torch.allclose(got, want, atol=1e-4), f"expected {want:.4f}, got {got:.4f}. Divide both logits by T and multiply the loss by T ** 2."


def test_teacher_frozen(m):
    """No gradient reaches the teacher"""
    for f in (m.forward_kl, m.reverse_kl):
        s, t = S.clone().requires_grad_(), T.clone().requires_grad_()
        f(s, t).backward()
        assert t.grad is None and s.grad.abs().sum() > 0, f"{f.__name__}: detach the teacher's logits, keep the student's"
