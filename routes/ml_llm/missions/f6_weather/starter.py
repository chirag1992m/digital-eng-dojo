import torch


def lat_weights(n_lat):
    """Relative surface area per latitude row, shape (n_lat,), normalised to mean 1.0.
    Row centres in radians: lat_i = ((i + 0.5) / n_lat) * pi - pi / 2; w = cos(lat); return w / w.mean()."""
    # TODO 1: compute lat in (-pi/2, +pi/2), take cos(lat), divide by w.mean()
    raise NotImplementedError


def weighted_mse(pred, target):
    """Area-weighted MSE over (..., lat, lon) -> scalar.
    Multiply squared error by lat_weights(pred.shape[-2]).to(pred.device)[:, None] and take .mean()."""
    # TODO 2: weight each latitude row by lat_weights and average over all elements
    raise NotImplementedError


def sphere_pad(x, p):
    """Spherical padding: (b, c, lat, lon) -> (b, c, lat + 2p, lon + 2p).
    Step 1 (poles first, handles p > 1): reverse the p boundary rows (.flip(2)) and shift by half = lon // 2
    (.roll(half, dims=-1)) on both top and bottom, then concatenate along dim=2.
    Step 2 (east-west after poles so corners wrap too): wrap the last p and first p columns along dim=-1."""
    # TODO 3: polar pad along dim=2 first (with .flip(2).roll(half, dims=-1)), then periodic pad along dim=-1
    raise NotImplementedError


def rollout(net, state, steps):
    """Residual autoregressive rollout: s_{t+1} = s_t + net(s_t) for `steps` steps.
    Must not mutate `state` in place. Returns (b, steps, c, lat, lon) stacked along dim=1."""
    # TODO 4: loop `steps` times, update state = state + net(state), append, stack along dim=1
    raise NotImplementedError
