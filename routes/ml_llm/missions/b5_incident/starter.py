"""Training is fine. Evaluation is fine. The chat server that uses the cache writes nonsense. More than one bug."""
import torch
import torch.nn as nn


def rope_table(head_dim, length, theta=10_000):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.arange(length).float()[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=1)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin, offset=0):
    n, half = x.shape[2], x.shape[-1] // 2
    cos, sin = cos[offset:offset + n], sin[offset:offset + n]
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


class CachedRopeAttention(nn.Module):
    def __init__(self, dim, num_heads, max_len=1024):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.W_query = nn.Linear(dim, dim, bias=False)
        self.W_key = nn.Linear(dim, dim, bias=False)
        self.W_value = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        cos, sin = rope_table(self.head_dim, max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cache_k = self.cache_v = None
        self.pos = 0

    def reset_cache(self):
        self.cache_k = self.cache_v = None

    def forward(self, x, use_cache=False):
        """x: (b, t, dim) -> (b, t, dim).
        With use_cache=True, incremental decoding (single tokens or multi-token chunks,
        including fresh conversations after reset_cache()) must match a full uncached pass.
        """
        b, t, d = x.shape
        split = lambda z: z.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = split(self.W_query(x)), split(self.W_key(x)), split(self.W_value(x))

        start = self.pos if use_cache else 0
        q = apply_rope(q, self.cos, self.sin)
        k = apply_rope(k, self.cos, self.sin)

        if use_cache:
            if self.cache_k is not None:
                k, v = torch.cat([self.cache_k, k], dim=2), torch.cat([self.cache_v, v], dim=2)
            self.cache_k, self.cache_v = k, v
            self.pos += t

        mask = torch.zeros(t, k.shape[2], dtype=torch.bool, device=x.device)
        if start == 0:
            mask = torch.ones_like(mask).triu(1)
        scores = (q @ k.transpose(2, 3) / self.head_dim**0.5).masked_fill(mask, -torch.inf)
        y = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        return self.out_proj(y)
