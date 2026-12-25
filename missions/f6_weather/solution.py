import torch


def lat_weights(n_lat):
    """Relative area of the cells in each latitude row, (n_lat,), scaled to mean 1. Row centres sit at (i + 0.5) / n_lat."""
    lat = (torch.arange(n_lat) + 0.5) / n_lat * torch.pi - torch.pi / 2
    w = torch.cos(lat)
    return w / w.mean()


def weighted_mse(pred, target):
    """(..., lat, lon). Mean squared error in which every square kilometre counts the same."""
    w = lat_weights(pred.shape[-2]).to(pred.device)
    return ((pred - target).pow(2) * w[:, None]).mean()


def sphere_pad(x, p):
    """(b, c, lat, lon) -> (b, c, lat + 2p, lon + 2p). East meets west. Beyond a pole, the world goes on
    on the other side: the nearest rows again, in reverse order and half a turn away."""
    half = x.shape[-1] // 2
    top = x[:, :, :p].flip(2).roll(half, dims=-1)
    bottom = x[:, :, -p:].flip(2).roll(half, dims=-1)
    x = torch.cat([top, x, bottom], dim=2)
    return torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)


def rollout(net, state, steps):
    """The network predicts the CHANGE over one step. Feed each result back in. Returns (b, steps, c, lat, lon)."""
    out = []
    for _ in range(steps):
        state = state + net(state)
        out.append(state)
    return torch.stack(out, dim=1)
