import torch


def quantize(w, bits, group_size=None):
    """Symmetric fake quantisation of a weight matrix (out, in): round to the grid and return floats again.
    group_size None: one scale for the whole tensor. Otherwise one scale per `group_size` neighbouring inputs in a row."""
    qmax = 2 ** (bits - 1) - 1
    if group_size is None:
        scale = w.abs().max() / qmax
        return torch.round(w / scale.clamp_min(1e-8)).clamp(-qmax, qmax) * scale
    g = w.reshape(w.shape[0], -1, group_size)
    scale = (g.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
    return (torch.round(g / scale).clamp(-qmax, qmax) * scale).reshape(w.shape)


def quantize_ste(w, bits, group_size=None):
    """Same values, but the gradient passes straight through to w (for quantisation-aware training)."""
    return w + (quantize(w, bits, group_size) - w).detach()


def bits_per_weight(bits, group_size=None, scale_bits=16):
    """Average storage per weight, one scale per group included. Ignore the single scale of the per-tensor case."""
    return bits if group_size is None else bits + scale_bits / group_size
