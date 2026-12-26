import torch
import torch.nn as nn
from lab.beyond import Encoder, ett, fit
from lab.train import autocast

CTX, H = 336, 96            # two weeks in, four days out
Q = [0.1, 0.5, 0.9]


class Forecaster(nn.Module):
    """One channel at a time, the same weights for all. Patches in, all future hours at once out."""

    def __init__(self, m, length, stride, dim=96, norm=True):
        super().__init__()
        self.m, self.length, self.stride, self.norm = m, length, stride, norm
        n = m.make_patches(torch.zeros(1, CTX), length, stride).shape[1]
        self.embed, self.pos = nn.Linear(length, dim), nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.enc, self.drop = Encoder(dim, 2, 4), nn.Dropout(0.3)
        self.head = nn.Linear(n * dim, H * len(Q))

    def forward(self, x):
        if self.norm:
            x, mean, std = self.m.normalize(x)
        h = self.enc(self.drop(self.embed(self.m.make_patches(x, self.length, self.stride)) + self.pos))
        y = self.head(self.drop(h.flatten(1))).view(-1, H, len(Q)).float()
        return self.m.denormalize(y, mean, std) if self.norm else y


def windows(x, step, d):
    """All (context, future) pairs of a split, every channel as its own series."""
    w = x.unfold(1, CTX + H, step).reshape(-1, CTX + H)
    return w[:, :CTX], w[:, CTX:]


def run(m, lab, patch=16):
    d = lab.device
    tr, va, te, names = ett(d, lab)
    te = torch.cat([va[:, -CTX:], te], 1)
    X, Y = windows(te, 8, d)
    q = torch.tensor(Q, device=d)
    mse = lambda p: (p - Y).pow(2).mean().item()
    lab.chart("mse", "Error on the last four months", "", "mean squared error", kind="bar")
    lab.chart("err", "Error by distance into the future", "hours ahead", "mean squared error")
    lab.chart("ex", "One forecast: oil temperature", "hours", "standardised value")
    res, preds = {}, {}
    day = X[:, -24:].repeat(1, H // 24)
    preds["same as yesterday"] = day
    preds["last value"] = X[:, -1:].expand(-1, H)

    lab.status("A plain linear map as the baseline to beat", 0.05)
    xm = lambda x: x - x[:, -1:]
    lin = nn.Linear(CTX, H).to(d)
    nn.init.constant_(lin.weight, 1 / CTX), nn.init.zeros_(lin.bias)

    def batch(n=512):
        c = torch.randint(7, (n,), device=d)
        s = torch.randint(tr.shape[1] - CTX - H + 1, (n,), device=d)
        w = tr[c[:, None], s[:, None] + torch.arange(CTX + H, device=d)]
        return w[:, :CTX], w[:, CTX:]

    def lloss(s):
        x, y = batch()
        return (lin(xm(x)).float() + x[:, -1:] - y).pow(2).mean()
    fit(lin.parameters(), lloss, lab.steps(1000), d, lr=1e-3, wd=0.0)
    with torch.no_grad():
        preds["linear"] = lin(xm(X)) + X[:, -1:]

    cover = {}
    for i, (name, norm) in enumerate((("patch transformer", True), ("without normalisation", False))):
        lab.status(f"Training: {name}", 0.2 + 0.4 * i)
        lab.seed(0)
        net = Forecaster(m, patch, patch, norm=norm).to(d)

        def loss(s):
            x, y = batch()
            return m.quantile_loss(net(x), y, q)
        fit(net.parameters(), loss, lab.steps(1000), d, lr=5e-4)
        net.eval()
        with torch.no_grad(), autocast(d):
            p = torch.cat([net(b) for b in X.split(1024)])
        preds[name], cover[name] = p[..., 1], 100 * ((Y >= p[..., 0]) & (Y <= p[..., 2])).float().mean().item()
        if norm:
            band = p
    for name, p in preds.items():
        res[name] = mse(p)
        lab.bar("mse", name, res[name])
        e = (p - Y).pow(2).mean(0)
        if name != "last value":
            for h in range(4, H + 1, 4):
                lab.point("err", name, h, e[h - 4:h].mean().item())
    per = len(X) // 7
    k = 6 * per + per // 2
    for h in range(-96, 0, 2):
        lab.point("ex", "history", h, X[k, h].item())
    for h in range(0, H, 2):
        lab.point("ex", "what happened", h, Y[k, h].item())
        for j, nm in enumerate(("10% line", "median forecast", "90% line")):
            lab.point("ex", nm, h, band[k, h, j].item())
    a, b = res["patch transformer"], res["same as yesterday"]
    lab.metric("Patch transformer", a, "MSE", f"{100 * (1 - a / b):.0f}% below “same as yesterday”")
    lab.metric("Linear map", res["linear"], "MSE", f"{CTX} × {H} weights, no attention")
    lab.metric("Without normalisation", res["without normalisation"], "MSE")
    lab.metric("Inside the 10% to 90% band", cover["patch transformer"], "%", "should be 80%")
    lab.answer("gain", 100 * (1 - a / b))
    lab.answer("cover", cover["patch transformer"])
    lab.goal(a <= 0.9 * b, f"MSE {a:.3f} against {b:.3f} for “same as yesterday”.")
