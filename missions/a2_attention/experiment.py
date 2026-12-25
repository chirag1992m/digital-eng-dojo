import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train, sample


def run(m, lab, n_heads=8):
    data = Chars(lab.device)
    steps = lab.steps(800)
    lab.chart("val", "Validation loss", "step", "nats per character", ref={"y": 1.4, "label": "suspicious below here"})

    def build(leak):
        lab.seed(0)
        model = GPT(data.vocab, 192, 4, n_heads, 128, attn=lambda i: m.MultiHeadAttention(192, 192, 128, n_heads)).to(lab.device)
        if leak:
            for b in model.blocks:
                b.att.mask = torch.triu(torch.ones(128, 128, device=lab.device), diagonal=2)
        return model

    out = {}
    for name, leak in (("your mask", False), ("sees one token ahead", True)):
        lab.status(f"Training: {name}")
        model = build(leak)
        out[name] = train(model, data, steps, lr=3e-3, eval_every=max(1, steps // 20), on_eval=lambda s, v, t: lab.point("val", name, s, v))
        start = torch.tensor([data.encode("ROMEO:\n")], device=lab.device)
        g = torch.Generator(lab.device).manual_seed(0)
        lab.text(f"Sample, {name}", data.decode(sample(model, start, 160, gen=g)[0]))
    lab.metric("Causal", out["your mask"], "nats")
    lab.metric("Leaky", out["sees one token ahead"], "nats")
    lab.answer("leak", out["sees one token ahead"])
    lab.goal(out["your mask"] < 1.75, f"Causal model at {out['your mask']:.3f}, target below 1.75.")
