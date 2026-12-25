import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train, autocast

TRAIN, DIM, HEADS = 128, 192, 6


def make_attention(m, theta, dev):
    class RopeAttention(nn.Module):
        scale = 1.0
        window = None

        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
            self.out_proj = nn.Linear(DIM, DIM, bias=False)

        def forward(self, x):
            b, t, d = x.shape
            q, k, v = self.qkv(x).view(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
            key = (RopeAttention.scale, t)
            if key not in tables:
                tables[key] = [z.to(dev) for z in m.compute_rope_params(d // HEADS, theta, t, RopeAttention.scale)]
            q, k = m.apply_rope(q, *tables[key]), m.apply_rope(k, *tables[key])
            if RopeAttention.window:  # causal, and at most `window` tokens back
                mask = torch.ones(t, t, dtype=torch.bool, device=x.device).tril().triu(1 - RopeAttention.window)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.out_proj(y.transpose(1, 2).reshape(b, t, d))
    tables = {}
    return RopeAttention


@torch.no_grad()
def by_position(model, data, length=1024, bs=16, batches=8):
    """Mean loss at each position, over held-out windows."""
    model.eval()
    g, tot = torch.Generator().manual_seed(5), 0
    for _ in range(batches):
        x, y = data.batch("val", bs, length, g)
        with autocast(data.val.device.type):
            z = model(x)
        tot = tot + F.cross_entropy(z.float().flatten(0, 1), y.flatten(), reduction="none").view(bs, length).mean(0)
    return tot / batches


def run(m, lab, theta=10000):
    data, steps, L = Chars(lab.device), lab.steps(800), 1024
    lab.chart("pos", f"Held-out loss by position. Training stopped at {TRAIN}", "position in the sequence", "nats per character", logx=True)
    lab.chart("val", "Validation loss while training (all within 128 tokens)", "step", "nats per character")
    lab.status("Training with learned positions", 0.05)
    lab.seed(0)
    learned = GPT(data.vocab, DIM, 4, HEADS, L).to(lab.device)
    a = train(learned, data, steps, lr=3e-3, on_eval=lambda s, v, t: lab.point("val", "learned", s, v))
    lab.status("Training with your RoPE", 0.45)
    lab.seed(0)
    Att = make_attention(m, theta, lab.device)
    rope = GPT(data.vocab, DIM, 4, HEADS, L, attn=lambda i: Att(), pos="none").to(lab.device)
    b = train(rope, data, steps, lr=3e-3, on_eval=lambda s, v, t: lab.point("val", "RoPE", s, v))

    lab.status("Reading 1,024 tokens with models trained on 128", 0.9)
    curves = {"learned": by_position(learned, data), "RoPE": by_position(rope, data)}
    Att.scale = TRAIN / L
    curves["RoPE, positions squeezed 8×"] = by_position(rope, data)
    Att.scale, Att.window = 1.0, TRAIN
    curves[f"RoPE, last {TRAIN} tokens only"] = by_position(rope, data)
    Att.window = None
    edges = [0, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024]
    for name, c in curves.items():
        for i, j in zip(edges, edges[1:]):
            lab.point("pos", name, (i + j) / 2, c[i:j].mean().item())
    far = {k: c[TRAIN:2 * TRAIN].mean().item() for k, c in curves.items()}
    end = {k: c[512:].mean().item() for k, c in curves.items()}
    inside = {k: c[64:TRAIN].mean().item() for k, c in curves.items()}
    for k in curves:
        lab.metric(k, far[k], "nats at 128-256", f"{inside[k]:.3f} at 64-128, {end[k]:.3f} at 512-1024")
    lab.answer("learned", far["learned"])
    lab.answer("rope", far["RoPE"])
    lab.goal(b < a + 0.02 and far["RoPE"] < far["learned"] - 0.5, f"RoPE {far['RoPE']:.2f} at positions 128-256, learned positions {far['learned']:.2f}.")
