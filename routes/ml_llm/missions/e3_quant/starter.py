import torch


def quantize(w, bits, group_size=None):
    """Symmetric absmax fake quantisation of a weight matrix (out, in) -> (out, in).
    group_size=None: one scale for the whole tensor; otherwise one scale per `group_size`
    neighbouring inputs along dim 1. Clamp scale with clamp_min(1e-8) to guard all-zero groups."""
    qmax = 2 ** (bits - 1) - 1
    # TODO 1 (per-tensor): scale = w.abs().max() / qmax; round(w / scale.clamp_min(1e-8)).clamp(-qmax, qmax) * scale
    # TODO 2 (per-group): reshape (out, -1, group_size), scale = (g.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8),
    #                     round, clamp, multiply by scale, and reshape back to w.shape
    raise NotImplementedError


def quantize_ste(w, bits, group_size=None):
    """Straight-through estimator (STE): forward value is quantize(w), backward gradient ∂ŵ/∂w = 1.
    w: (out, in) -> (out, in)."""
    # TODO 3: w + (quantize(w, bits, group_size) - w).detach()
    raise NotImplementedError


def bits_per_weight(bits, group_size=None, scale_bits=16):
    """Effective storage per weight: b_eff = bits (per-tensor) or bits + scale_bits / group_size."""
    # TODO 4: return bits if group_size is None else bits + scale_bits / group_size
    raise NotImplementedError
