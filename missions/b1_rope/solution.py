import torch


def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, position_scale=1.0):
    """Returns cos and sin, each (context_length, head_dim). position_scale < 1 squeezes positions together."""
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(context_length).float() * position_scale
    angles = positions[:, None] * inv_freq[None, :]       # (context_length, head_dim // 2)
    angles = torch.cat([angles, angles], dim=1)           # (context_length, head_dim)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin, offset=0):
    """x: (batch, num_heads, seq_len, head_dim). The first token of x sits at position `offset`."""
    seq_len, head_dim = x.shape[-2:]
    x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2:]
    cos, sin = cos[offset:offset + seq_len], sin[offset:offset + seq_len]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)
