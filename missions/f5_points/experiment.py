import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.beyond import Encoder, SOLIDS, fit, solids, tumble
from lab.train import autocast


class PointModel(nn.Module):
    """Local patches of points become tokens. The position of a token is the place of its centre."""

    def __init__(self, m, centers=32, k=24, dim=128):
        super().__init__()
        self.m, self.c, self.k = m, centers, k
        self.point = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, dim))
        self.place = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, dim))
        self.enc, self.head = Encoder(dim, 3, 4), nn.Linear(dim, 8)

    def forward(self, xyz):
        with torch.no_grad(), torch.autocast(xyz.device.type, enabled=False):
            xyz = self.m.center_and_scale(xyz)
            c = xyz.gather(1, self.m.farthest_points(xyz, self.c)[..., None].expand(-1, -1, 3))
            g = self.m.group(xyz, c, self.k)
        return self.head(self.enc(self.m.pool(self.point(g * 4)) + self.place(c)).mean(1))


class Flat(nn.Module):
    """The naive way: glue all coordinates together, in file order."""

    def __init__(self, m, points):
        super().__init__()
        self.m = m
        self.net = nn.Sequential(nn.Linear(3 * points, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 8))

    def forward(self, xyz):
        return self.net(self.m.center_and_scale(xyz).flatten(1))


def run(m, lab, points=256):
    d, steps = lab.device, lab.steps(800)
    lab.chart("acc", "Naming eight solids", "training step", "accuracy on new shapes, %", ref={"y": 12.5, "label": "guessing"})
    lab.chart("drop", "Fewer points at test time", "points kept", "accuracy, %", logx=True)

    @torch.no_grad()
    def score(net, turn=False, keep=None, shuffle=False, n=2000):
        net.eval()
        hit = 0
        for _ in range(n // 500):
            x, y = solids(500, points, d)
            if turn:
                x = x @ tumble(500, d)
            if shuffle:
                x = x[:, torch.randperm(points, device=d)]
            if keep:
                x = x[:, :keep]
            with autocast(d):
                hit += (net(x).argmax(-1) == y).sum().item()
        net.train()
        return 100 * hit / n

    nets = {}
    for i, name in enumerate(("coordinates glued together", "groups of points", "groups, trained on tumbled shapes")):
        lab.status(f"Training: {name}", i / 3)
        lab.seed(0)
        net = nets[name] = (Flat(m, points) if i == 0 else PointModel(m)).to(d)

        def loss(s):
            x, y = solids(128, points, d)
            if i == 2:
                x = x @ tumble(128, d)
            return F.cross_entropy(net(x).float(), y)
        fit(net.parameters(), loss, steps, d, lr=1e-3, on_step=lambda s, l: lab.point("acc", name, s, score(net, turn=i == 2, n=1000)))
    lab.status("Testing", 0.97)
    flat, grp, rob = nets.values()
    up, down, fixed = score(grp), score(grp, turn=True), score(rob, turn=True)
    for k in (32, 64, 128, 256):
        lab.point("drop", "groups of points", k, score(grp, keep=k))
    x, y = solids(500, points, d)
    grp.eval()
    with torch.no_grad():
        o = torch.randperm(points, device=d)
        same = 100 * (grp(x).argmax(-1) == grp(x[:, o]).argmax(-1)).float().mean().item()
    lab.metric("Groups of points", up, "%", "upright shapes, any heading")
    lab.metric("Coordinates glued together", score(flat), "%")
    lab.metric("Same answer after shuffling the points", same, "%")
    lab.metric("Groups, shape tipped over", down, "%", "never seen in training")
    lab.metric("The same, trained on tumbled shapes", fixed, "%")
    lab.answer("tip", down)
    lab.answer("flat", score(flat))
    lab.goal(up >= 90, f"{up:.0f}% of new upright shapes are named correctly, target 90%.")
