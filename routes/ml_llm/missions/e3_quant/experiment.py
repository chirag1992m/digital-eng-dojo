import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.base_lm import base_lm
from lab.data import Chars
from lab.train import autocast, train, val_loss

GROUP = 32


def plant_outliers(model, k):
    """Multiply one value channel per head by k and divide the matching input of out_proj by k.
    The function stays exactly the same; the weights now have outliers, as real LLM weights do."""
    with torch.no_grad():
        for b in model.blocks:
            d = b.att.out_proj.weight.shape[1]
            idx = torch.arange(0, d, d // b.att.n_heads)
            b.att.qkv.weight[2 * d + idx] *= k
            b.att.out_proj.weight[:, idx] /= k


def linears(model):
    return [l for b in model.blocks for l in b.modules() if isinstance(l, nn.Linear)]


class Fake(nn.Module):
    """A linear layer that sees its weight through the straight-through quantiser."""

    def __init__(self, lin, f):
        super().__init__()
        self.weight, self.bias, self.f = lin.weight, lin.bias, f

    def forward(self, x):
        return F.linear(x, self.f(self.weight), self.bias)


def wrap(module, f):
    for n, c in module.named_children():
        if isinstance(c, nn.Linear):
            setattr(module, n, Fake(c, f))
        else:
            wrap(c, f)


def run(m, lab, outlier=20, qat_steps=200):
    data = Chars(lab.device)
    base = base_lm(lab, data).eval()
    fp = val_loss(base, data)
    planted = copy.deepcopy(base)
    plant_outliers(planted, outlier)
    lab.metric("Full precision", fp, "nats")
    lab.metric("With planted outliers", val_loss(planted, data), "nats", "same function, different weights")
    grid = [("one scale per tensor", None), ("one scale per row", "row"), (f"one scale per {GROUP} weights", GROUP)]
    lab.chart("clean", "Rounding after training: trained weights", "bits", "validation loss", ref={"y": fp, "label": "full precision"})
    lab.chart("out", f"The same model with {outlier}× outliers", "bits", "validation loss", ref={"y": fp, "label": "full precision"})
    res = {}
    for ch, src in (("clean", base), ("out", planted)):
        for name, g in grid:
            for bits in (8, 6, 5, 4, 3, 2):
                q = copy.deepcopy(src)
                with torch.no_grad():
                    for l in linears(q):
                        l.weight.copy_(m.quantize(l.weight, bits, l.weight.shape[1] if g == "row" else g))
                res[ch, g, bits] = v = val_loss(q, data)
                lab.point(ch, name, bits, v)
    lab.chart("qat", "2 bits: train through the rounding", "step", "validation loss", ref={"y": fp, "label": "full precision"})
    lab.status("Quantisation-aware training at 2 bits")
    q = copy.deepcopy(base)
    for b in q.blocks:
        wrap(b, lambda w: m.quantize_ste(w, 2, GROUP))
    lab.point("qat", "2 bits, trained through", 0, val_loss(q, data))
    steps = lab.steps(qat_steps)
    after = train(q, data, steps, lr=5e-4, eval_every=max(1, steps // 8), on_eval=lambda s, v, t: lab.point("qat", "2 bits, trained through", s, v))
    lab.chart("size", "Storage of a 70B model", "", "GB", kind="bar")
    for name, b, g in (("16-bit", 16, None), ("4-bit, per tensor", 4, None), ("4-bit, groups of 32", 4, 32), ("2-bit, groups of 32", 2, 32)):
        lab.bar("size", name, 70 * m.bits_per_weight(b, g) / 8)
    lab.metric("4 bits, per tensor / per group", f"{res['clean', None, 4]:.2f} / {res['clean', GROUP, 4]:.2f}", "nats", "without planted outliers")
    lab.metric("4 bits, outliers, per tensor / per group", f"{res['out', None, 4]:.2f} / {res['out', GROUP, 4]:.2f}", "nats")
    lab.metric("2 bits, after rounding / after training through it", f"{res['clean', GROUP, 2]:.2f} / {after:.2f}", "nats")
    lab.answer("group4", res["clean", GROUP, 4] - fp)
    lab.answer("outlier", res["out", None, 4])
    lab.goal(res["clean", GROUP, 4] - fp < 0.05, f"4 bits in groups of {GROUP} cost {res['clean', GROUP, 4] - fp:+.3f} nats, target below 0.05.")
