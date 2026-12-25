import time

import torch
from lab.cached import CachedAttention, rollback
from lab.data import Chars
from lab.gpt import GPT
from lab.harness import WORK
from lab.train import autocast, sync, train, val_loss

CTX = 256


def model_for(lab, data, dim, layers, steps, name, frac):
    steps = lab.steps(steps)
    make = lambda: GPT(data.vocab, dim, layers, 8, CTX, attn=lambda i: CachedAttention(dim, 8, CTX)).to(lab.device)
    f = WORK / "cache" / f"spec-{dim}-{layers}-{steps}.pt"
    lab.seed(0)
    model = make()
    if f.exists():
        model.load_state_dict(torch.load(f, map_location=lab.device, weights_only=True))
        return model.eval()
    lab.status(f"First use: training the {name} (cached afterwards)", frac)
    train(model, data, steps, lr=1e-3 if layers > 8 else 2e-3, bs=32, ctx=CTX, eval_every=10**9)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f)
    return model.eval()


@torch.inference_mode()
def plain(target, start, n, temp, g):
    target.reset_cache()
    x, out = start, []
    for _ in range(n):
        p = torch.softmax(target(x, use_cache=True)[:, -1].float() / temp, -1)
        x = torch.multinomial(p, 1, generator=g)
        out.append(x)
    return torch.cat(out, 1)[0].tolist()


@torch.inference_mode()
def speculative(m, target, draft, start, n, temp, k, g, cpu):
    dev, seq = start.device, start[0].tolist()
    target.reset_cache()
    draft.reset_cache()
    P, rounds, accepted = len(seq), 0, 0
    while len(seq) - P < n:
        kk = min(k, CTX - len(seq) - 1)
        x, toks, qs = torch.tensor([seq[draft.current_pos:]], device=dev), [], []
        for _ in range(kk):
            q = torch.softmax(draft(x, use_cache=True)[:, -1].float() / temp, -1)
            x = torch.multinomial(q, 1, generator=g)
            toks.append(x)
            qs.append(q)
        toks = torch.cat(toks, 1)
        inp = torch.cat([torch.tensor([seq[target.current_pos:]], device=dev), toks], 1)
        p = torch.softmax(target(inp, use_cache=True)[0, -kk - 1:].float() / temp, -1)
        both = torch.cat([toks.float().T, torch.cat(qs), p[:-1]], 1).cpu()  # one transfer per round
        last = p[-1:].cpu()
        new = m.verify(both[:, 0].long().tolist(), both[:, 1:1 + p.shape[1]], torch.cat([both[:, 1 + p.shape[1]:], last]), cpu)
        seq += new
        rounds += 1
        accepted += len(new) - 1
        rollback(target, len(seq) - 1)
        rollback(draft, min(draft.current_pos, len(seq) - 1))
    return seq[P:], rounds, accepted


def run(m, lab, temperature=0.8, draft_layers=2):
    data, dev = Chars(lab.device), lab.device
    target = model_for(lab, data, 384, 16, 900, "target", 0.0)
    draft = model_for(lab, data, 256, draft_layers, 700, "draft", 0.4)
    lab.metric("Target / draft parameters", f"{target.n_params() / 1e6:.1f}M / {draft.n_params() / 1e6:.1f}M")
    lab.metric("Target / draft validation loss", f"{val_loss(target, data, 32, CTX):.2f} / {val_loss(draft, data, 32, CTX):.2f}", "nats")
    start, n = data.val[None, 1000:1016], 200
    lab.chart("speed", "Measured speed, batch size 1", "draft length k", "tokens per second")
    lab.chart("acc", "Draft tokens accepted per round", "draft length k", "tokens")
    lab.chart("rate", "Share of drafted tokens that survive", "draft length k", "share")

    def best(f, reps=4):
        t = []
        for r in range(reps):
            g, c = torch.Generator(dev).manual_seed(r), torch.Generator().manual_seed(r)
            sync(dev)
            t0 = time.perf_counter()
            with autocast(dev):
                out = f(g, c)
            sync(dev)
            t.append((time.perf_counter() - t0, out))
        return min(x[0] for x in t), [x[1] for x in t]

    lab.status("Timing the target alone", 0.7)
    best(lambda g, c: plain(target, start, 40, temperature, g), 1)  # warm-up
    t, outs = best(lambda g, c: plain(target, start, n, temperature, g))
    base = n / t
    lab.text("Target alone", data.decode(outs[0]))
    speeds, first = {}, None
    ks = [1, 2, 3, 4, 6, 8, 12]
    for i, k in enumerate(ks):
        lab.status(f"Timing k = {k}", 0.75 + 0.25 * i / len(ks))
        t, outs = best(lambda g, c: speculative(m, target, draft, start, n, temperature, k, g, c))
        toks = sum(len(o[0]) for o in outs) / len(outs)
        rounds, accd = sum(o[1] for o in outs), sum(o[2] for o in outs)
        speeds[k] = max(n / t, 0.0)
        lab.point("speed", "speculative", k, speeds[k])
        lab.point("speed", "target alone", k, base)
        lab.point("acc", "measured", k, accd / rounds)
        lab.point("rate", "accepted / drafted", k, accd / rounds / k)
        if k == 1:
            first = accd / rounds
        if k == 4:
            lab.text("Speculative, k = 4", data.decode(outs[0][0]))
    for k in ks:
        lab.point("acc", "if every token had the k = 1 rate", k, sum(first**j for j in range(1, k + 1)))
    kb = max(speeds, key=speeds.get)
    lab.metric("Target alone", base, "tokens/s")
    lab.metric("Best speculative", speeds[kb], "tokens/s", f"k = {kb}")
    lab.metric("Acceptance of the first draft token", first)
    lab.answer("accept", 100 * first)
    lab.answer("speedup", speeds[kb] / base)
    lab.goal(speeds[kb] > 1.2 * base, f"{speeds[kb] / base:.2f}× faster at k = {kb}, target 1.2×.")
