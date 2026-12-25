import torch
import torch.nn.functional as F
from lab.beyond import Encoder, FASHION, fashion, fit
from lab.train import autocast


def run(m, lab, patch=4):
    xtr, ytr, xte, yte = fashion(lab.device, lab)
    lab.chart("acc", "Fashion-MNIST, test images", "training step", "accuracy, %")
    lab.chart("size", "Patch size against accuracy", "tokens per image", "accuracy, %", kind="scatter")
    steps, dim, res = lab.steps(1500), 128, {}

    @torch.no_grad()
    def score(net, n=None):
        net.eval()
        with autocast(lab.device):
            p = torch.cat([net(b).argmax(1) for b in xte[:n].split(1000)])
        net.train()
        return 100 * (p == yte[:n]).float().mean().item(), p

    plans = [(f"patch {patch}", patch, True), (f"patch {patch}, no positions", patch, False), ("patch 14", 14, True)]
    for i, (name, p, pos) in enumerate(plans):
        lab.status(f"Training: {name}", i / 3)
        lab.seed(0)
        net = m.ViT(Encoder(dim, 4, 4), 28, 1, p, dim, 10, positions=pos).to(lab.device)

        def loss(s):
            i = torch.randint(len(xtr), (256,), device=lab.device)
            return F.cross_entropy(net(xtr[i]).float(), ytr[i])

        fit(net.parameters(), loss, steps, lab.device, lr=2e-3, on_step=lambda s, l: lab.point("acc", name, s, score(net, 2000)[0]))
        res[name], pred = score(net)
        lab.point("size", name, (28 // p) ** 2, res[name])
        lab.metric(name, res[name], "%", f"{(28 // p) ** 2} tokens of {p * p} pixels")
        if i == 0:
            c = torch.zeros(10, 10, device=lab.device).index_put_((yte, pred), torch.ones(len(yte), device=lab.device), accumulate=True)
            c.fill_diagonal_(0)
            a, b = divmod(int(c.argmax()), 10)
            lab.metric("Most common mistake", f"{FASHION[a]} → {FASHION[b]}", "", f"{int(c[a, b])} of 1,000")
    full, blind, big = (res[n] for n, _, _ in plans)
    lab.answer("nopos", full - blind)
    lab.answer("big", big)
    lab.goal(full >= 86, f"{full:.1f}% on 10,000 test images, target 86%.")
