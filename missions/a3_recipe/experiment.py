import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.train import autocast, lm_loss, val_loss

PEAKS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def run(m, lab, warmup=0.1):
    data, steps = Chars(lab.device), lab.steps(500)
    lab.chart("sweep", "Final loss against peak learning rate", "peak learning rate", "validation loss", logx=True)
    lab.chart("curve", "Training loss at the highest rate, 3e-2", "step", "nats per character")
    lab.chart("norm", "Gradient norm before clipping, at 3e-2", "step", "global L2 norm", logy=True)
    out, k = {}, 0
    for name, full in (("constant, no clipping", False), ("your recipe", True)):
        for peak in PEAKS:
            lab.status(f"{name}, learning rate {peak:g}", k / (2 * len(PEAKS)))
            k += 1
            lab.seed(0)
            model = GPT(data.vocab, 192, 4, 6, 128).to(lab.device)
            opt = torch.optim.AdamW(m.param_groups(model, 0.05), lr=peak, betas=(0.9, 0.95))
            g = torch.Generator().manual_seed(0)
            for s in range(steps):
                if full:
                    for grp in opt.param_groups:
                        grp["lr"] = m.lr_at(s, steps, peak, max(1, int(warmup * steps)), 1e-5, peak * 0.05)
                x, y = data.batch("train", 64, 128, g)
                with autocast(lab.device):
                    loss = lm_loss(model, x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                n = m.clip_grad_norm(model.parameters(), 1.0 if full else 1e9)
                opt.step()
                if peak == PEAKS[-1] and s % 10 == 0:
                    lab.point("curve", name, s, loss.item())
                    lab.point("norm", name, s, float(n))
            out[full, peak] = v = min(val_loss(model, data), 10.0)
            lab.point("sweep", name, peak, v)
    c, r = [min(out[f, p] for p in PEAKS) for f in (False, True)]
    lab.metric("Best constant", c, "nats")
    lab.metric("Best with your recipe", r, "nats")
    for p in PEAKS:
        lab.metric(f"At {p:g}", out[False, p] - out[True, p], "nats gained", f"constant {out[False, p]:.3f}, recipe {out[True, p]:.3f}")
    lab.answer("low", "constant" if out[False, 3e-4] < out[True, 3e-4] else "your recipe")
    lab.answer("high", out[False, 1e-2] - out[True, 1e-2])
    lab.goal(r < c, f"Best recipe {r:.3f} against best constant rate {c:.3f}.")
