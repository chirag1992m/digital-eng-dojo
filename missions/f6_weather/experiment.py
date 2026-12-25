import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.beyond import Planet, fit

LEAD = 24


class Net(nn.Module):
    """A small residual ConvNet. `pad` decides what it sees at the edge of the map."""

    def __init__(self, pad, dim=64, layers=5):
        super().__init__()
        self.pad = pad
        self.first = nn.Conv2d(3, dim, 5)
        self.mid = nn.ModuleList(nn.Conv2d(dim, dim, 5) for _ in range(layers))
        self.last = nn.Conv2d(dim, 3, 1)
        nn.init.zeros_(self.last.weight), nn.init.zeros_(self.last.bias)
        self.where = nn.Parameter(torch.zeros(1, dim, Planet.H, 1))      # climate depends on latitude, not on longitude

    def forward(self, x):
        h = self.first(self.pad(x, 2)) + self.where
        for c in self.mid:
            h = h + c(self.pad(F.gelu(h), 2))
        return self.last(F.gelu(h))


def run(m, lab, finetune=4):
    d = lab.device
    planet = Planet(d)
    lab.chart("lead", "Forecast error by lead time", "steps ahead (6 toy hours each)", "RMSE, area-weighted")
    lab.chart("edge", "Where the error is, one step ahead", "longitude, degrees", "RMSE")
    lab.seed(1)
    lab.status("Running the toy planet", 0.0)
    test = planet.run(64, LEAD + 1)
    train = torch.cat([planet.run(128, 32) for _ in range(8 if d == "cuda" else 2)])
    rmse = lambda p, t: m.weighted_mse(p, t).sqrt().item()
    flat = lambda x, p: F.pad(x, (p, p, p, p))

    def batch(n, k):
        i, s = torch.randint(len(train), (n,), device=d), torch.randint(32 - k, (n,), device=d)
        return train[i[:, None], s[:, None] + torch.arange(k + 1, device=d)]

    def loss_of(net, k, n):
        def loss(s):
            x = batch(n, k)
            return m.weighted_mse(m.rollout(net, x[:, 0], k).float(), x[:, 1:])
        return loss

    def curve(name, pred):
        e = [rmse(pred[:, t], test[:, t + 1]) for t in range(LEAD)]
        for t, v in enumerate(e):
            lab.point("lead", name, t + 1, v)
        return e

    keep = curve("nothing changes", test[:, :1].expand(-1, LEAD, -1, -1, -1))
    clim = rmse(train.mean((0, 1)).expand_as(test[:, 1:]), test[:, 1:])
    res, nets, steps = {}, {}, lab.steps(1200)
    for i, (name, pad) in enumerate((("flat map", flat), ("round planet", m.sphere_pad))):
        lab.status(f"Training on single steps: {name}", 0.05 + 0.3 * i)
        lab.seed(0)
        net = nets[name] = Net(pad).to(d)
        fit(net.parameters(), loss_of(net, 1, 32), steps, d, lr=2e-3, wd=0.0)
        with torch.no_grad():
            p = m.rollout(net, test[:, 0], LEAD).float()
        res[name] = curve(name, p)
        e = (p[:, 0] - test[:, 1]).pow(2).mean((0, 1, 2)).sqrt()
        for j in range(0, 64, 1):
            lab.point("edge", name, j * 360 / 64, e[j].item())
        if name == "flat map":
            seam, inner = e[[0, 1, 62, 63]].mean().item(), e[16:48].mean().item()
    if finetune > 1:
        lab.status(f"Training on: the round planet, now {finetune} steps in a row", 0.7)
        net = nets["round planet"]
        fit(net.parameters(), loss_of(net, finetune, 16), steps // 3, d, lr=5e-4, wd=0.0)
        with torch.no_grad():
            res["tuned on rollouts"] = curve("tuned on rollouts", m.rollout(net, test[:, 0], LEAD).float())
    best = res.get("tuned on rollouts", res["round planet"])
    lab.metric("“Nothing changes”, 12 steps ahead", keep[11], "RMSE")
    lab.metric("Always the average state", clim, "RMSE", "the level at which a forecast is worthless")
    lab.metric("Round planet, 1 and 12 steps", f"{res['round planet'][0]:.3f} / {res['round planet'][11]:.3f}", "RMSE")
    lab.metric("Flat map, 1 and 12 steps", f"{res['flat map'][0]:.3f} / {res['flat map'][11]:.3f}", "RMSE")
    if finetune > 1:
        lab.metric("After tuning on rollouts, 1 and 12 steps", f"{best[0]:.3f} / {best[11]:.3f}", "RMSE")
    lab.answer("seam", seam / inner)
    lab.answer("grow", res["round planet"][11] / res["round planet"][0])
    lab.goal(best[11] < 0.5 * keep[11], f"12 steps ahead: {best[11]:.3f} against {keep[11]:.3f} for “nothing changes”, target half.")
