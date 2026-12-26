import copy
import torch
import torch.nn as nn


class Tiny(nn.Module):
    def __init__(self, drop=0.0):
        super().__init__()
        self.e, self.d, self.o = nn.Embedding(11, 16), nn.Dropout(drop), nn.Linear(16, 11)

    def forward(self, x):
        return self.o(self.d(self.e(x)))


def batches(n, bs=2):
    return [(torch.randint(11, (bs, 6)), torch.randint(11, (bs, 6))) for _ in range(n)]


def test_accumulate(m):
    """Accumulated gradients equal the gradient of one large batch"""
    a = Tiny()
    b, bs = copy.deepcopy(a), batches(4)
    m.accumulate(a, bs)
    m.loss_on(b, torch.cat([x for x, _ in bs]), torch.cat([y for _, y in bs])).backward()
    r = (a.o.weight.grad.norm() / b.o.weight.grad.norm()).item()
    assert abs(r - 1) < 1e-3, f"the accumulated gradient is {r:.2f}× the large-batch gradient. AdamW hides this. Clipping does not."


def test_mean_loss(m):
    """accumulate reports the mean loss"""
    a, bs = Tiny(), batches(4)
    want = sum(m.loss_on(a, x, y).item() for x, y in bs) / 4
    got = m.accumulate(a, bs)
    assert abs(got - want) < 1e-4, f"reported {got:.3f}, the mean over micro-batches is {want:.3f}"


def test_eval_mode(m):
    """evaluate leaves the model in training mode"""
    a = Tiny(0.5).train()
    m.evaluate(a, batches(1))
    assert a.training, "after evaluate the model is still in eval mode, so dropout stays off for the rest of the run"


def test_lr_schedule(m):
    """The learning rate follows the number of updates"""
    seen, orig = [], torch.optim.AdamW.step

    def spy(self, *a, **k):
        seen.append(self.param_groups[0]["lr"])
        return orig(self, *a, **k)
    torch.optim.AdamW.step = spy
    try:
        m.fit(Tiny(), lambda: batches(1)[0], batches(1), 40, accum=4, peak_lr=1e-2, eval_every=100)
    finally:
        torch.optim.AdamW.step = orig
    mid = m.lr_at(20, 40, 1e-2, 2)
    assert len(seen) == 40, f"expected 40 optimizer updates, saw {len(seen)}"
    assert abs(seen[20] - mid) < 1e-6, f"at update 20 of 40 the learning rate is {seen[20]:.1e}, the schedule says {mid:.1e}. What does the counter count?"
