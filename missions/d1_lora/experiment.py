import copy

import torch
import torch.nn.functional as F
from lab.base_lm import base_lm
from lab.data import Chars
from lab.train import autocast, val_loss

A, B, MAX = "say: ", "\nSHOUT: ", 64


def pairs(data, split, n, seed):
    """'say: <words>\\nSHOUT: <WORDS>\\n', padded. Returns ids, prompt lengths, total lengths."""
    d, g = getattr(data, split), torch.Generator().manual_seed(seed)
    text = "".join(c if c.isalpha() else " " for c in data.decode(d[:200_000].tolist())).lower()
    text = " ".join(text.split())
    ids, pl, tl = [], [], []
    for i, k in zip(torch.randint(len(text) - 30, (n,), generator=g).tolist(), torch.randint(8, 21, (n,), generator=g).tolist()):
        s = text[i:i + k].strip() or "aye"
        p = A + s + B
        full = p + s.upper() + "\n"
        pl.append(len(p))
        tl.append(len(full))
        ids.append(data.encode(full.ljust(MAX, " ")))
    dev = data.train.device
    return torch.tensor(ids, device=dev), torch.tensor(pl, device=dev), torch.tensor(tl, device=dev)


@torch.no_grad()
def char_acc(model, test):
    """Greedy decoding, free-running: share of answer characters that are right."""
    ids, pl, tl = test
    model.eval()
    out = ids.clone()
    for t in range(int(pl.min()), int(tl.max())):
        with autocast(ids.device.type):
            nxt = model(out[:, :t])[:, -1].argmax(-1)
        out[:, t] = torch.where((t >= pl) & (t < tl), nxt, out[:, t])
    pos = torch.arange(MAX, device=ids.device)
    ans = (pos >= pl[:, None]) & (pos < tl[:, None])
    return ((out == ids) & ans).sum().item() / ans.sum().item(), out


class Off(torch.nn.Module):
    def forward(self, x):
        return 0.0


def run(m, lab, alpha="2 × rank", steps=400):
    data, dev = Chars(lab.device), lab.device
    base = base_lm(lab, data)
    tr, te = pairs(data, "train", 4000, 1), pairs(data, "val", 200, 2)
    old = val_loss(base, data)
    steps = lab.steps(steps)
    lab.chart("task", "New task: characters right on held-out lines", "step", "share correct")
    lab.chart("forget", "What it did to the old model", "trainable parameters", "loss on Shakespeare after tuning", kind="scatter", logx=True, ref={"y": old, "label": "before"})
    lab.chart("params", "Trainable parameters", "", "share of the model, %", kind="bar")
    total, res = base.n_params(), {}
    runs = [("full fine-tuning", None, True)] + [(f"LoRA rank {r}", r, True) for r in (1, 4, 16)] + [("rank 16, prompt not masked", 16, False)]
    for i, (name, rank, mask) in enumerate(runs):
        lab.status(f"Tuning: {name}", i / len(runs))
        lab.seed(0)
        model = copy.deepcopy(base)
        if rank:
            m.add_lora(model, rank, 2 * rank if str(alpha) == "2 × rank" else 16)
            model.to(dev)
        ps = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(ps, lr=2e-3 if rank else 5e-4, weight_decay=0.0)
        n, g = sum(p.numel() for p in ps), torch.Generator().manual_seed(0)
        for s in range(steps):
            j = torch.randint(len(tr[0]), (64,), generator=g).to(dev)
            pl = tr[1][j] if mask else torch.ones_like(tr[1][j])
            x, y = m.make_targets(tr[0][j], pl, tr[2][j])
            model.train()
            with autocast(dev):
                loss = F.cross_entropy(model(x).float().flatten(0, 1), y.flatten(), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (s + 1) % max(1, steps // 8) == 0:
                a, out = char_acc(model, te)
                lab.point("task", name, s + 1, a)
        res[name] = (a, val_loss(model, data))
        lab.point("forget", name, n, res[name][1])
        lab.bar("params", name, 100 * n / total)
        lab.text(name, "\n".join(data.decode(o[:t]).strip() for o, t in zip(out[:3], te[2][:3])))
    # the adapter can be taken off again
    for q in list(model.modules()):
        if isinstance(q, m.LinearWithLoRA):
            q.lora = Off()
    lab.metric("Shakespeare loss before", old, "nats")
    lab.metric("After full fine-tuning", res["full fine-tuning"][1], "nats")
    lab.metric("After LoRA rank 16, adapter on", res["LoRA rank 16"][1], "nats")
    lab.metric("Adapter removed", val_loss(model, data), "nats")
    lab.metric("Task, prompt masked / not", f"{res['LoRA rank 16'][0]:.0%} / {res['rank 16, prompt not masked'][0]:.0%}")
    lab.answer("r1", 100 * res["LoRA rank 1"][0])
    lab.answer("forget", res["LoRA rank 16"][1] - old)
    lab.goal(res["LoRA rank 16"][0] > 0.9, f"Rank 16 gets {res['LoRA rank 16'][0]:.0%} of the characters right, target 90%.")
