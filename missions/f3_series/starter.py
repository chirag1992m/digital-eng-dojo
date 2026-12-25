import torch


def normalize(x, eps=1e-5):
    """x: (b, t), one window per row. Returns the scaled window, its mean and its std, each (b, 1)."""
    # TODO 1
    raise NotImplementedError


def denormalize(y, mean, std):
    """Undo it for a forecast (b, h) or (b, h, q)."""
    # TODO 2
    raise NotImplementedError


def make_patches(x, length, stride):
    """(b, t) -> (b, n, length). Patches end exactly at the newest value; leftovers are dropped at the OLD end."""
    # TODO 3
    raise NotImplementedError


def quantile_loss(pred, target, quantiles):
    """Pinball loss. pred (b, h, q), target (b, h), quantiles (q,). Mean over everything."""
    # TODO 4: with miss = target - pred, the cost is q * miss if the target is above, (q - 1) * miss if it is below
    raise NotImplementedError
