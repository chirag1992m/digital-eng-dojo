import torch
import torch.nn as nn
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train, val_loss, autocast

DIM, HEADS = 192, 6


@torch.no_grad()
def biggest_logit(model, data):
    """Largest |q·k| / sqrt(head_dim) in any layer, on held-out text."""
    seen, hooks = [], []
    for b in model.blocks:
        def look(mod, args):
            q, k = mod.qk(args[0])
            seen.append((q.float() @ k.float().transpose(2, 3) / mod.head_dim**0.5).abs().max().item())
        hooks.append(b.att.register_forward_pre_hook(look))
    with autocast(data.val.device.type):
        model(data.batch("val", 16, 128, torch.Generator().manual_seed(3))[0])
    [h.remove() for h in hooks]
    return max(seen)


def run(m, lab, high_lr=0.03, seeds=1):
    data, steps = Chars(lab.device), lab.steps(500)
    swi = lambda i: m.FeedForward(DIM, int(8 / 3 * DIM))
    variants = {"GPT-2 block": (nn.LayerNorm, None, False), "+ RMSNorm": (m.RMSNorm, None, False),
                "+ SwiGLU": (m.RMSNorm, swi, False), "+ QK-Norm": (m.RMSNorm, swi, True)}
    rates = {"normal": 3e-3, "high": high_lr}
    lab.chart("val", f"Validation loss at the high rate, {high_lr:g}", "step", "nats per character")
    lab.chart("final", "Final validation loss", "block, each row adds one part", "nats per character", kind="bar")
    lab.chart("logit", "Largest attention logit after training", "block", "|q · k| / √head_dim", kind="bar")
    out, top, k = {}, {}, 0
    for name, (norm, ff, qkn) in variants.items():
        for rate, lr in rates.items():
            runs, tops = [], []
            for seed in range(seeds):
                lab.status(f"{name}, learning rate {lr:g}, seed {seed + 1}", k / (8 * seeds))
                k += 1
                lab.seed(seed)
                model = GPT(data.vocab, DIM, 4, HEADS, 128, attn=lambda i: m.Attention(DIM, HEADS, qkn), ff=ff, norm=norm).to(lab.device)
                cb = (lambda s, v, t: lab.point("val", name, s, min(v, 8))) if rate == "high" and seed == 0 else None
                train(model, data, steps, lr=lr, seed=seed, eval_every=max(1, steps // 12), on_eval=cb)
                runs.append(min(val_loss(model, data, batches=16), 10.0))
                tops.append(biggest_logit(model, data))
            out[name, rate], top[name, rate] = sum(runs) / seeds, sum(tops) / seeds
            lab.bar("final", name, out[name, rate], f"rate {lr:g}")
            lab.bar("logit", name, top[name, rate], f"rate {lr:g}")
        lab.metric(name, out[name, "high"], "nats at the high rate", f"{out[name, 'normal']:.3f} at 3e-3. Largest logits {top[name, 'normal']:.0f} and {top[name, 'high']:.0f}.")
    a, b = "GPT-2 block", "+ QK-Norm"
    lab.answer("gain", max(0.0, out[a, "high"] - out[b, "high"]))
    lab.answer("rms", out["+ RMSNorm", "normal"] - out[a, "normal"])
    lab.goal(out[b, "high"] < out[a, "high"] - 0.1 and out[b, "normal"] < out[a, "normal"] + 0.02, f"At {high_lr:g} your block reaches {out[b, 'high']:.3f}, the GPT-2 block {out[a, 'high']:.3f}.")
