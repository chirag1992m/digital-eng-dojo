import torch


def lat_weights(n_lat):
    """Relative area of the cells in each latitude row, (n_lat,), scaled to mean 1. Row centres sit at (i + 0.5) / n_lat."""
    # TODO 1
    raise NotImplementedError


def weighted_mse(pred, target):
    """(..., lat, lon). Mean squared error in which every square kilometre counts the same."""
    # TODO 2
    raise NotImplementedError


def sphere_pad(x, p):
    """(b, c, lat, lon) -> (b, c, lat + 2p, lon + 2p). East meets west. Beyond a pole, the world goes on
    on the other side: the nearest rows again, in reverse order and half a turn away."""
    # TODO 3
    raise NotImplementedError


def rollout(net, state, steps):
    """The network predicts the CHANGE over one step. Feed each result back in. Returns (b, steps, c, lat, lon)."""
    # TODO 4
    raise NotImplementedError
