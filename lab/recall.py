"""Synthetic memory tasks. Text at this scale hardly needs long-range memory, so we test it directly."""
import torch
import torch.nn.functional as F
from .train import autocast


class Recall:
    """n writes, a gap of filler, then n_ask questions about randomly chosen written keys. Chance level is 1 / n_vals.
    One token is one write, i.e. a (key, value) pair, so the task tests memory and nothing else."""

    def __init__(self, n_pairs=8, gap=96, n_keys=12, n_vals=8, spread=1, n_ask=32, device="cpu"):
        self.n_ask = n_ask
        self.spread = spread  # tokens per write: the write itself, then spread-1 filler
        self.n, self.gap, self.K, self.V, self.device = n_pairs, gap, n_keys, n_vals, device
        self.vocab = n_keys * n_vals + n_keys + 1
        self.ctx = n_pairs * spread + gap + n_ask

    def batch(self, bs):
        d, n = self.device, self.n
        keys = torch.rand(bs, self.K, device=d).argsort(1)[:, :n]
        vals = torch.randint(self.V, (bs, n), device=d)
        perm = torch.randint(n, (bs, self.n_ask), device=d)
        fill = torch.full((bs, self.gap), self.K * self.V + self.K, device=d)
        writes = torch.full((bs, n * self.spread), self.K * self.V + self.K, device=d)
        writes[:, ::self.spread] = keys * self.V + vals
        x = torch.cat([writes, fill, self.K * self.V + keys.gather(1, perm)], 1)
        y = torch.full_like(x, -100)
        y[:, n * self.spread + self.gap:] = vals.gather(1, perm)
        return x, y


class Overwrite:
    """One token writes (key, value); another token asks for a key. The right answer is the LAST value written."""

    def __init__(self, n_keys=8, n_vals=8, length=64, device="cpu"):
        self.K, self.V, self.ctx, self.device = n_keys, n_vals, length, device
        self.vocab = n_keys * n_vals + n_keys
        self.active = n_keys  # keys in use; fit(curriculum=True) starts with few and adds more

    def batch(self, bs):
        d, T = self.device, self.ctx
        k = torch.randint(self.active, (bs, T), device=d)
        v = torch.randint(self.V, (bs, T), device=d)
        ask = torch.rand(bs, T, device=d) < 0.4
        # index of the last write of the same key before t
        same = (k[:, :, None] == k[:, None, :]) & ~ask[:, None, :] & torch.ones(T, T, dtype=torch.bool, device=d).tril(-1)
        last = (same * torch.arange(1, T + 1, device=d)).amax(-1) - 1
        ok = ask & (last >= 0)
        self.dist = torch.arange(T, device=d) - last
        y = v.gather(1, last.clamp(min=0)).masked_fill(~ok, -100)
        return torch.where(ask, self.K * self.V + k, k * self.V + v), y


def fit(model, task, steps, lr=2e-3, bs=128, aux_weight=0.0, on_eval=None, eval_every=None, amp=True, curriculum=False):
    import contextlib
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    ctx = lambda: autocast(task.device) if amp else contextlib.nullcontext()
    model.train()
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 40) * min(1.0, 0.05 + 1.5 * (1 - s / steps))
        if curriculum:
            task.active = min(task.K, 4 + int(task.K * 2 * s / steps))
        x, y = task.batch(bs)
        with ctx():
            loss = F.cross_entropy(model(x).float().flatten(0, 1), y.flatten(), ignore_index=-100)
            if aux_weight:
                loss = loss + aux_weight * model.aux()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if on_eval and ((s + 1) % (eval_every or max(1, steps // 10)) == 0):
            now, task.active = getattr(task, "active", 0), getattr(task, "K", 0)
            on_eval(s + 1, accuracy(model, task, 2, amp))
            task.active = now
            model.train()
    task.active = task.K
    return accuracy(model, task, amp=amp)


@torch.no_grad()
def accuracy(model, task, batches=8, amp=True):
    model.eval()
    hit = n = 0
    for _ in range(batches):
        x, y = task.batch(256)
        with autocast(task.device) if amp else torch.no_grad():
            p = model(x).argmax(-1)
        m = y != -100
        hit += (p == y)[m].sum().item()
        n += m.sum().item()
    return hit / n


@torch.no_grad()
def accuracy_by_distance(model, task, edges, batches=8, amp=True):
    """Overwrite only: accuracy split by how many tokens ago the answer was written. edges = [1, 8, 16, ...]"""
    model.eval()
    hit, n = [0] * (len(edges) - 1), [0] * (len(edges) - 1)
    for _ in range(batches):
        x, y = task.batch(256)
        with autocast(task.device) if amp else torch.no_grad():
            p = model(x).argmax(-1)
        for i in range(len(edges) - 1):
            m = (y != -100) & (task.dist >= edges[i]) & (task.dist < edges[i + 1])
            hit[i] += (p == y)[m].sum().item()
            n[i] += m.sum().item()
    return [h / max(1, c) for h, c in zip(hit, n)]
