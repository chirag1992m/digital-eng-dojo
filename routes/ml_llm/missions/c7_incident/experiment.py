import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.harness import ROOT, load_module
from lab.train import train


def run(m, lab, aux=0.02):
    good = load_module(ROOT / "missions" / "c7_incident" / "solution.py", "healthy")
    data, dim, layers, experts, k = Chars(lab.device), 192, 3, 8, 2
    steps = lab.steps(400)
    lab.chart("val", "Validation loss", "step", "nats per character")
    lab.chart("aux", "Balancing loss, all layers (3.0 = perfectly even)", "step", "value")
    lab.chart("load", "Last layer: share of token slots at the end", "expert", "%", kind="bar", ref={"y": 100 / experts, "label": "fair share"})
    out = {}
    for i, (name, mod) in enumerate((("this code", m), ("healthy", good))):
        lab.status(f"Training: {name}", i / 2)
        lab.seed(0)
        model = GPT(data.vocab, dim, layers, 6, 128, ff=lambda _: mod.MoEFeedForward(dim, 192, experts, k)).to(lab.device)
        seen = []

        def step(s, loss):
            seen.append(model.blocks[-1].ff.load.float().cpu())
            lab.point("aux", name, s, float(model.aux().detach()))

        v = train(model, data, steps, lr=3e-3, aux_weight=aux, eval_every=max(1, steps // 10), on_eval=lambda s, l, t: lab.point("val", name, s, l), on_step=step)
        h = torch.stack(seen) * 100
        share = h[-5:].mean(0)
        for e, x in enumerate(share.tolist()):
            lab.bar("load", e + 1, x, name)
        if i == 0:
            rows = torch.stack([c.mean(0) for c in h.chunk(min(25, len(h)))]).T
            lab.heat("heat", "Load per expert over training, this code", [[round(x, 1) for x in r] for r in rows.tolist()], "training →", "expert", "% of token slots in the last layer")
        out[name] = (v, share.max().item())
        lab.metric(name, v, "nats", f"busiest expert {share.max():.0f}% of the slots")
    lab.answer("cause", "It is computed without a gradient, so the router never receives it")
