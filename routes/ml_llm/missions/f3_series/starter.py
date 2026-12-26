import torch


def normalize(x, eps=1e-5):
    """Per-window RevIN normalisation.
    x: (b, t) -> returns (z, mean, std) with z (b, t) and mean, std each (b, 1).
    Use population std (unbiased=False) and add eps outside the sqrt so flat windows stay finite."""
    # TODO 1: mean = x.mean(dim=1, keepdim=True), std = x.std(dim=1, keepdim=True, unbiased=False) + eps
    raise NotImplementedError


def denormalize(y, mean, std):
    """Invert normalize for a 2-D forecast (b, h) or 3-D quantile forecast (b, h, q).
    mean, std are (b, 1); for 3-D y, add a trailing axis (b, 1, 1) before y * std + mean."""
    # TODO 2: handle both y.dim() == 2 and y.dim() == 3
    raise NotImplementedError


def make_patches(x, length, stride):
    """Slice (b, t) -> (b, n, length) with n = (t - length) // stride + 1.
    Patches end exactly at index t - 1; leftovers are dropped at the OLD end:
    start = t - (length + (n - 1) * stride)."""
    # TODO 3: slice x[:, start:] then .unfold(1, length, stride)
    raise NotImplementedError


def quantile_loss(pred, target, quantiles):
    """Pinball loss averaged over (b, h, q).
    pred: (b, h, q), target: (b, h), quantiles: (q,).
    Broadcast miss = target[..., None] - pred  ((b, h, 1) - (b, h, q) -> (b, h, q)),
    then average torch.maximum(quantiles * miss, (quantiles - 1) * miss)."""
    # TODO 4: compute miss with trailing axis on target, then mean pinball loss
    raise NotImplementedError
