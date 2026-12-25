import torch
import torch.nn as nn
from lab.data import Chars
from lab.gpt import GPT
from lab.recall import Recall, accuracy, fit
from lab.train import train, val_loss


class Newest(nn.Module):
    """Stands in for the indexer: the newer a token, the higher its score."""

    def forward(self, x):
        b, t, _ = x.shape
        return torch.arange(t, device=x.device, dtype=torch.float32).expand(b, t, t)


def set_k(model, k):
    for b in model.blocks:
        b.att.topk = k


def swap(model, make):
    for b in model.blocks:
        b.att.indexer = make()


def run(m, lab, kl=1.0):
    ks = [1, 2, 4, 8, 16, 32, 64]
    lab.chart("recall", "Recall task: find 1 of 8 values in 232 tokens", "tokens kept per query (k)", "accuracy, %", logx=True, ref={"y": 12.5, "label": "guessing"})
    lab.chart("text", "Real text: loss after switching to top-k", "tokens kept per query (k)", "validation loss, nats", logx=True)
    lab.status("Dense attention on the recall task, while the indexer learns to imitate it", 0.0)
    lab.seed(0)
    task = Recall(8, 192, device=lab.device)
    dim = 128
    model = GPT(task.vocab, dim, 2, 4, task.ctx, attn=lambda i: m.SparseAttention(dim, dim, 4)).to(lab.device)
    dense = fit(model, task, lab.steps(500), lr=3e-3, bs=128, aux_weight=kl)
    lab.metric("Dense attention", 100 * dense, "%", "recall accuracy")
    lab.metric("Index loss (KL)", float(model.aux()) / 2, "nats", "average per layer after warm-up")

    trained = [b.att.indexer for b in model.blocks]
    acc = {}
    choices = (("trained indexer", None), ("untrained indexer", lambda: m.LightningIndexer(dim).to(lab.device)), ("newest k tokens", Newest))
    for name, make in choices:
        lab.status(f"Top-k evaluation: {name}", 0.4)
        if make:
            swap(model, make)
        for k in ks:
            set_k(model, k)
            acc[name, k] = 100 * accuracy(model, task, 4)
            lab.point("recall", name, k, acc[name, k])
    for b, i in zip(model.blocks, trained):
        b.att.indexer = i

    lab.status("The same on Tiny Shakespeare", 0.55)
    data = Chars(lab.device)
    lab.seed(0)
    lm = GPT(data.vocab, 192, 3, 6, 128, attn=lambda i: m.SparseAttention(192, 192, 6)).to(lab.device)
    base = train(lm, data, lab.steps(600), lr=3e-3, aux_weight=kl)
    kept = [b.att.indexer for b in lm.blocks]
    rise = {}
    for name, make in (("trained indexer", None), ("newest k tokens", Newest)):
        if make:
            swap(lm, make)
        for k in ks + [128]:
            set_k(lm, k)
            v = val_loss(lm, data)
            rise[name, k] = v - base
            lab.point("text", name, k, v)
    for b, i in zip(lm.blocks, kept):
        b.att.indexer = i
    lab.metric("Text, k = 16", rise["trained indexer", 16], "nats worse than dense", f"the newest 16 tokens instead: {rise['newest k tokens', 16]:+.3f}")
    lab.answer("learned", acc["trained indexer", 4])
    lab.answer("lm", max(0.0, rise["trained indexer", 16]))
    a, b, c = (acc[n, 8] for n in ("trained indexer", "untrained indexer", "newest k tokens"))
    lab.goal(a - max(b, c) >= 40, f"k = 8: trained {a:.0f}%, untrained {b:.0f}%, newest tokens {c:.0f}%.")
