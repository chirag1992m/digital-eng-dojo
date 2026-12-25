"""The shared Shakespeare base model for post-training and inference missions. Trained once, then cached."""
import torch
from .gpt import GPT
from .harness import WORK
from .train import train


def base_lm(lab, data, dim=256, layers=4, heads=8, ctx=128, steps=1000, quiet=False):
    steps = lab.steps(steps)
    f = WORK / "cache" / f"lm-{dim}-{layers}-{heads}-{ctx}-{steps}.pt"
    model = GPT(data.vocab, dim, layers, heads, ctx).to(lab.device)
    if f.exists():
        model.load_state_dict(torch.load(f, map_location=lab.device, weights_only=True))
        return model
    if not quiet:
        lab.status("First use: training the base model (cached afterwards)")
    lab.seed(0)
    model = GPT(data.vocab, dim, layers, heads, ctx).to(lab.device)
    train(model, data, steps, lr=2e-3, ctx=ctx, eval_every=10**9)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f)
    return model
