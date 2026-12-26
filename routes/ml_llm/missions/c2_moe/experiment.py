import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train


class DenseSwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(dim, hidden, bias=False), nn.Linear(dim, hidden, bias=False), nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


def run(m, lab, aux=0.02):
    data, dim, layers, experts, k, hidden = Chars(lab.device), 192, 3, 8, 2, 192
    steps = lab.steps(500)
    lab.chart("val", "Validation loss", "step", "nats per character")
    lab.chart("load", "Who gets the tokens in the last layer, at the end", "expert", "% of token slots", kind="bar", ref={"y": 100 / experts, "label": "fair share"})
    final, share, params = {}, {}, {}
    for name, kind, w in (("MoE, no balancing", "moe", 0.0), ("MoE, balanced", "moe", aux), ("dense, same active size", "dense", 0.0)):
        lab.status(f"Training: {name}")
        lab.seed(0)
        ff = (lambda i: m.MoEFeedForward(dim, hidden, experts, k)) if kind == "moe" else (lambda i: DenseSwiGLU(dim, hidden * k))
        model = GPT(data.vocab, dim, layers, 6, 128, ff=ff).to(lab.device)
        seen = []
        rec = (lambda s, l: seen.append(model.blocks[-1].ff.load.float().cpu())) if kind == "moe" else None
        final[name] = train(model, data, steps, lr=3e-3, aux_weight=w, eval_every=max(1, steps // 10),
                            on_eval=lambda s, v, t: lab.point("val", name, s, v), on_step=rec)
        n = sum(p.numel() for b in model.blocks for p in b.ff.parameters())
        params[name] = n
        if kind == "moe":
            h = torch.stack(seen)                       # (time, experts)
            share[name] = h[-5:].mean(0) * 100
            rows = torch.stack([c.mean(0) for c in h.chunk(min(25, len(h)))]).T * 100
            lab.heat(f"heat{w}", f"Load per expert over training: {name}", [[round(v, 1) for v in r] for r in rows.tolist()], "training →", "expert", "% of token slots in the last layer")
            for e, v in enumerate(share[name].tolist()):
                lab.bar("load", e + 1, v, name)
    a, b, d = final.values()
    lab.metric("No balancing", a, "nats", f"busiest expert {share['MoE, no balancing'].max():.0f}%, idlest {share['MoE, no balancing'].min():.1f}%")
    lab.metric("Balanced", b, "nats", f"busiest expert {share['MoE, balanced'].max():.0f}%, idlest {share['MoE, balanced'].min():.1f}%")
    lab.metric("Dense", d, "nats", f"{params['dense, same active size'] / 1e6:.2f}M feed-forward parameters, all active. The MoE holds {params['MoE, balanced'] / 1e6:.2f}M and uses {params['MoE, balanced'] * k / experts / 1e6:.2f}M per token.")
    lab.answer("busy", share["MoE, no balancing"].max())
    lab.answer("gain", d - b)
    s = share["MoE, balanced"]
    lab.goal(s.max() <= 25 and s.min() >= 4, f"Balanced: busiest {s.max():.1f}%, idlest {s.min():.1f}%.")
