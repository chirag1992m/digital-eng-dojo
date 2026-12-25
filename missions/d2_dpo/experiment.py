import copy

import torch
from lab.base_lm import base_lm
from lab.data import Chars
from lab.train import autocast, sample, val_loss

P, N = 24, 64  # prompt and answer length in characters


@torch.no_grad()
def write(model, data, n, seed):
    dev = data.train.device
    g = torch.Generator(dev).manual_seed(seed)
    start = data.train[torch.randint(len(data.train) - P, (n,), device=dev, generator=g)[:, None] + torch.arange(P, device=dev)]
    with autocast(dev.type):
        return sample(model, start, N, temperature=1.0, gen=g)


def run(m, lab, steps=160):
    data, dev = Chars(lab.device), lab.device
    base = base_lm(lab, data).eval()
    nl = data.stoi["\n"]
    breaks = lambda ids: (ids[:, P:] == nl).float().sum(1)

    lab.status("Sampling 4,000 pairs from the base model and ranking them")
    a, b = write(base, data, 8000, 1), None
    # pairs share a prompt: regenerate the second answer from the same start
    with torch.no_grad(), autocast(dev):
        b = sample(base, a[:, :P], N, temperature=1.0, gen=torch.Generator(dev).manual_seed(2))
    na, nb = breaks(a), breaks(b)
    keep = (na != nb).nonzero().squeeze(1)[:4000]
    swap = (nb > na)[keep, None]
    chosen, rejected = torch.where(swap, b[keep], a[keep]), torch.where(swap, a[keep], b[keep])
    mask = torch.cat([torch.zeros(P), torch.ones(N)]).to(dev).expand(len(keep), -1)

    lab.chart("lp", "Implicit reward: log-prob against the reference (beta = 0.1)", "step", "nats per answer")
    lab.chart("pref", "Does it do what was preferred?", "step", "line breaks per 100 characters")
    lab.chart("damage", "What it costs", "beta", "loss on held-out Shakespeare", logx=True, ref={"y": val_loss(base, data), "label": "before"})
    lab.chart("dpo", "DPO loss", "step", "loss", ref={"y": 0.6931, "label": "log 2: no preference learned"})
    rate0 = breaks(write(base, data, 500, 9)).mean().item() / N * 100
    steps, betas, res = lab.steps(steps), [0.01, 0.1, 0.3, 1.0], {}
    for i, beta in enumerate(betas):
        lab.status(f"DPO with beta = {beta}", i / len(betas))
        lab.seed(0)
        model = copy.deepcopy(base)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.0)
        g = torch.Generator().manual_seed(0)
        for s in range(steps):
            j = torch.randint(len(chosen), (64,), generator=g).to(dev)
            both, mk = torch.cat([chosen[j], rejected[j]]), torch.cat([mask[j], mask[j]])
            model.train()
            with autocast(dev):
                pl = model(both).float()
                with torch.no_grad():
                    rl = base(both).float()
            pc, pr = m.compute_logprobs(pl, both, mk).chunk(2)
            rc, rr = m.compute_logprobs(rl, both, mk).chunk(2)
            loss, wc, wr = m.compute_dpo_loss(pc, pr, rc, rr, beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if s % 10 == 0 or s == steps - 1:
                lab.point("dpo", f"beta {beta}", s, loss.item())
                if beta == 0.1:
                    lab.point("lp", "chosen", s, wc)
                    lab.point("lp", "rejected", s, wr)
            if (s + 1) % max(1, steps // 5) == 0:
                out = write(model, data, 500, 9)
                rate = breaks(out).mean().item() / N * 100
                lab.point("pref", f"beta {beta}", s + 1, rate)
        res[beta] = dict(rate=rate, loss=val_loss(model, data), c=float(wc), r=float(wr))
        lab.point("damage", "after DPO", beta, res[beta]["loss"])
        if beta in (0.01, 0.1, 1.0):
            lab.text(f"Sample, beta {beta}", data.decode(out[0]))
    lab.metric("Line breaks before", rate0, "per 100 characters")
    for beta in betas:
        lab.metric(f"beta {beta}", res[beta]["rate"], "per 100 characters", f"held-out loss {res[beta]['loss']:.2f}, chosen {res[beta]['c']:+.0f}, rejected {res[beta]['r']:+.0f}")
    lab.answer("chosen", "falls" if res[0.1]["c"] < -1 else "rises" if res[0.1]["c"] > 1 else "stays about the same")
    lab.answer("damage", res[0.1]["loss"])
    lab.goal(res[0.1]["rate"] > 2 * rate0, f"At beta 0.1, line breaks went from {rate0:.1f} to {res[0.1]['rate']:.1f} per 100 characters, target: double.")
