import torch
import torch.nn as nn
import torch.nn.functional as F


def is_nope_layer(layer_idx, rope_per_nope=3):
    """0-based cadence: True on every (rope_per_nope + 1)-th layer.
    Formula: (layer_idx + 1) % (rope_per_nope + 1) == 0  (e.g. r=3 -> layers 3, 7, 11; r=1 -> 1, 3, 5)."""
    # TODO 1: return True when this layer should omit RoPE
    raise NotImplementedError


def rope_tables(head_dim, max_len, theta=10_000.0):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.arange(max_len).float()[:, None] * inv[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    t, half = x.shape[2], x.shape[-1] // 2
    c, s = cos[:t].to(x.dtype), sin[:t].to(x.dtype)
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * c + rot * s


class GatedAttention(nn.Module):
    """Causal attention with optional RoPE and a Qwen3-Next-style output gate before out_proj."""

    def __init__(self, d_in, d_out, num_heads, use_rope=True, gated=True, max_len=512, theta=10_000.0):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out, self.num_heads, self.head_dim = d_out, num_heads, d_out // num_heads
        self.use_rope, self.gated = use_rope, gated
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        # TODO 2: create self.W_gate = nn.Linear(d_in, d_out, bias=True) when gated is True, else None
        #         (bias=True lets channels learn a default open/closed threshold independent of x)
        self.W_gate = None
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        cos, sin = rope_tables(self.head_dim, max_len, theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        # Skip t < 16 when t > 16 because early causal rows have few keys and naturally put high weight on pos 0
        self.sink_mass = None

    def forward(self, x):
        """x: (b, t, d_in) -> (b, t, d_out). Computes out_proj(context * sigmoid(W_gate(x))) when gated."""
        b, t, _ = x.shape
        split = lambda z: z.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = split(self.W_query(x)), split(self.W_key(x)), split(self.W_value(x))

        # TODO 3: if self.use_rope is True, rotate q and k with apply_rope(..., self.cos, self.sin)

        scores = (q @ k.transpose(2, 3)) / (self.head_dim ** 0.5)
        mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        weights = torch.softmax(scores.masked_fill(mask, -torch.inf), dim=-1)
        if t > 16:
            self.sink_mass = weights[:, :, 16:, 0].mean().detach()
        else:
            self.sink_mass = weights[:, :, :, 0].mean().detach()

        y = (weights @ v).transpose(1, 2).reshape(b, t, self.d_out)
        # TODO 4: if self.gated, apply per-channel gate y = y * torch.sigmoid(self.W_gate(x)),
        #         then return self.out_proj(y)
        raise NotImplementedError
