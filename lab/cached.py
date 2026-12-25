"""Causal attention with a preallocated KV cache that can be rolled back, as speculative decoding needs."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CachedAttention(nn.Module):
    def __init__(self, dim, n_heads, ctx):
        super().__init__()
        self.n_heads, self.ctx, self.n = n_heads, ctx, 0
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.k = self.v = None

    def reset_cache(self):
        self.n = 0

    def forward(self, x, use_cache=False):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        if not use_cache:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            if self.k is None or self.k.shape[0] != b or self.k.dtype != k.dtype:
                self.k = k.new_zeros(b, self.n_heads, self.ctx, d // self.n_heads)
                self.v = torch.zeros_like(self.k)
            s, e = self.n, self.n + t
            self.k[:, :, s:e], self.v[:, :, s:e], self.n = k, v, e
            mask = None if t == 1 else torch.ones(t, e, dtype=torch.bool, device=x.device).tril(s)
            y = F.scaled_dot_product_attention(q, self.k[:, :, :e], self.v[:, :, :e], attn_mask=mask)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


def rollback(model, n):
    """Forget everything after the first n cached tokens."""
    model.current_pos = n
    for blk in model.blocks:
        blk.att.n = n
