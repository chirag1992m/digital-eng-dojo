import torch


def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, position_scale=1.0):
    """Returns cos and sin, each (context_length, head_dim). position_scale < 1 squeezes positions together."""
    assert head_dim % 2 == 0
    # TODO 1: head_dim // 2 inverse frequencies, from 1 down to about 1 / theta_base
    # TODO 2: angle = position * position_scale * inverse frequency. Repeat the angles for both halves of the vector.
    raise NotImplementedError


def apply_rope(x, cos, sin, offset=0):
    """x: (batch, num_heads, seq_len, head_dim). The first token of x sits at position `offset`."""
    # TODO 3: rotate each pair (x[i], x[i + head_dim // 2]) by its angle
    raise NotImplementedError
