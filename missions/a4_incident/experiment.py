import torch
import torch.nn as nn
from lab.data import Chars
from lab.gpt import GPT, FeedForward
from lab.harness import ROOT, load_module

CAUSE = "The learning-rate schedule runs too fast"


class DropFF(FeedForward):
    def __init__(self, dim):
        super().__init__(dim)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        return self.drop(self.net(x))


def run(m, lab, accum=4):
    data = Chars(lab.device)
    updates = lab.steps(300)
    good = load_module(ROOT / "missions" / "a4_incident" / "solution.py", "healthy")
    lab.chart("val", "Validation loss", "update", "nats per character")
    lab.chart("train", "Training loss as logged", "update", "nats per character")
    lab.chart("norm", "Gradient norm before clipping", "update", "global L2 norm")
    res = {}
    for name, mod in (("this code", m), ("last month's healthy run", good)):
        lab.status(f"Training: {name}")
        lab.seed(0)
        g = torch.Generator().manual_seed(0)
        model = GPT(data.vocab, 192, 4, 6, 128, ff=lambda i: DropFF(192)).to(lab.device)
        vb = [data.batch("val", 64, 128, torch.Generator().manual_seed(9)) for _ in range(4)]

        def log(update, train, grad_norm, val):
            if update % 5 == 0:
                lab.point("train", name, update, train)
                lab.point("norm", name, update, grad_norm)
            if val is not None:
                lab.point("val", name, update + 1, val)
                res[name] = val
        mod.fit(model, lambda: data.batch("train", 16, 128, g), vb, updates, accum=accum, eval_every=max(1, updates // 20), log=log)
    a, b = res["this code"], res["last month's healthy run"]
    lab.metric("This code", a, "nats")
    lab.metric("Healthy run", b, "nats")
    lab.metric("Gap", a - b, "nats")
    lab.answer("cause", CAUSE)
