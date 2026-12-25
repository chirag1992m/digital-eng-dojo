import torch


def quantize(w, bits, group_size=None):
    """Symmetric fake quantisation of a weight matrix (out, in): round to the grid and return floats again.
    group_size None: one scale for the whole tensor. Otherwise one scale per `group_size` neighbouring inputs in a row."""
    qmax = 2 ** (bits - 1) - 1
    # TODO 1: one scale for everything
    # TODO 2: one scale per group. w.shape[1] is always a multiple of group_size.
    raise NotImplementedError


def quantize_ste(w, bits, group_size=None):
    """Same values, but the gradient passes straight through to w (for quantisation-aware training)."""
    # TODO 3: round() has zero gradient almost everywhere. One line with detach() fixes that.
    raise NotImplementedError


def bits_per_weight(bits, group_size=None, scale_bits=16):
    """Average storage per weight, one scale per group included. Ignore the single scale of the per-tensor case."""
    # TODO 4
    raise NotImplementedError
