import torch


def normalize(x, eps=1e-5):
    """x: (b, t), one window per row. Returns the scaled window, its mean and its std, each (b, 1)."""
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False) + eps
    return (x - mean) / std, mean, std


def denormalize(y, mean, std):
    """Undo it for a forecast (b, h) or (b, h, q)."""
    if y.dim() == 3:
        mean, std = mean[..., None], std[..., None]
    return y * std + mean


def make_patches(x, length, stride):
    """(b, t) -> (b, n, length). Patches end exactly at the newest value; leftovers are dropped at the OLD end."""
    n = (x.shape[1] - length) // stride + 1
    start = x.shape[1] - (length + (n - 1) * stride)
    return x[:, start:].unfold(1, length, stride)


def quantile_loss(pred, target, quantiles):
    """Pinball loss. pred (b, h, q), target (b, h), quantiles (q,). Mean over everything."""
    miss = target[..., None] - pred
    return torch.maximum(quantiles * miss, (quantiles - 1) * miss).mean()
