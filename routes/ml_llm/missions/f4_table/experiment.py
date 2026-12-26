import time
import torch
import torch.nn.functional as F
from lab.beyond import Encoder, fit, tables
from lab.train import autocast

FEATS, TEST = 6, 64


def logistic(x, y, n):
    """Regularised logistic regression, one per table, fitted by Newton steps."""
    x = torch.cat([x, torch.ones_like(x[..., :1])], -1).double()
    a, t = x[:, :n], y[:, :n].double()
    w = torch.zeros(len(x), x.shape[-1], 1, device=x.device, dtype=torch.double)
    eye = torch.eye(x.shape[-1], device=x.device, dtype=torch.double) * 1.0
    for _ in range(12):
        p = (a @ w)[..., 0].sigmoid()
        g = a.transpose(1, 2) @ (p - t)[..., None] + eye @ w
        w = w - torch.linalg.solve((a * (p * (1 - p))[..., None]).transpose(1, 2) @ a + eye, g)
    return ((x[:, n:] @ w)[..., 0] > 0).long()


def neighbours(x, y, n, k=5):
    d = torch.cdist(x[:, n:], x[:, :n])
    return (y[:, :n].gather(1, d.topk(min(k, n), largest=False).indices.flatten(1)).view(len(x), -1, min(k, n)).float().mean(-1) > 0.5).long()


def run(m, lab, dim=128):
    d = lab.device
    lab.chart("train", "Learning to learn", "training step, 64 new tables each", "accuracy on new tables, %", ref={"y": 50, "label": "guessing"})
    lab.chart("rows", "More training rows", "training rows in the table", "accuracy on new tables, %", logx=True)
    lab.seed(0)
    net = m.TableModel(Encoder(dim, 5, 4), FEATS, dim).to(d)

    @torch.no_grad()
    def score(n, tasks=400, fn=None, kind="mixed", seed=1):
        torch.manual_seed(seed)
        x, y = tables(tasks, n + TEST, FEATS, d, kind)
        if fn:
            p = fn(m.scale_columns(x, n), y, n)
        else:
            net.eval()
            with autocast(d):
                p = net(x, y, n).argmax(-1)
            net.train()
        return 100 * (p == y[:, n:]).float().mean().item()

    lab.status("Training on random tables. No table is ever seen twice.", 0.0)
    gen = torch.Generator().manual_seed(0)

    def loss(s):
        n = int(torch.randint(8, 129, (1,), generator=gen))
        x, y = tables(64, n + TEST, FEATS, d)
        return F.cross_entropy(net(x, y, n).float().flatten(0, 1), y[:, n:].flatten())

    def tick(s, l):
        lab.status("Training on random tables. No table is ever seen twice.", 0.9 * s / steps)
        st = torch.random.get_rng_state(), torch.cuda.get_rng_state(d) if lab.is_cuda else None
        lab.point("train", "transformer", s, score(64))
        torch.random.set_rng_state(st[0])
        if st[1] is not None:
            torch.cuda.set_rng_state(st[1], d)
    steps = lab.steps(4000)
    fit(net.parameters(), loss, steps, d, lr=1e-3, wd=0.01, on_step=tick)

    lab.status("Comparing on tables nobody has seen", 0.92)
    res = {}
    for n in (8, 16, 32, 64, 128):
        for name, fn in (("transformer", None), ("logistic regression", logistic), ("5 nearest rows", neighbours)):
            res[name, n] = score(n, fn=fn)
            lab.point("rows", name, n, res[name, n])
    x, y = tables(200, 64 + TEST, FEATS, d)
    net.eval()
    with torch.no_grad():
        a = net(x, y, 64)
        o = torch.randperm(64, device=d)
        b = net(torch.cat([x[:, o], x[:, 64:]], 1), torch.cat([y[:, o], y[:, 64:]], 1), 64)
        t = time.time()
        net(x[:1], y[:1], 64).argmax(-1).cpu()
        ms = 1000 * (time.time() - t)
    same = 100 * (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    lab.metric("Transformer, 64 rows", res["transformer", 64], "%")
    lab.metric("Logistic regression, 64 rows", res["logistic regression", 64], "%", "fitted to each table")
    lab.metric("5 nearest rows, 64 rows", res["5 nearest rows", 64], "%")
    lab.metric("Same prediction after shuffling the rows", same, "%")
    lab.metric("Time for a new table", ms, "ms", "no fitting, one forward pass")
    gap = res["transformer", 64] - res["logistic regression", 64]
    lab.answer("gap", gap)
    lab.answer("few", res["transformer", 8])
    lab.goal(gap >= 3, f"{gap:+.1f} points against logistic regression with 64 training rows, target +3.")
