import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.gpt import GPT

NAME = "reference entry"
NOTE = "GQA 8:2 + RoPE + QK-Norm, SwiGLU, Muon"
BATCH = 64
AUX_WEIGHT = 0.0


class RoPEGroupedAttention(nn.Module):
    """GQA with rotary positions and QK-Norm: the three missions of act 2 in one layer."""

    def __init__(self, dim, num_heads, num_kv_groups, rope, norm, ctx=128):
        super().__init__()
        self.h, self.g, self.hd, self.rope = num_heads, num_kv_groups, dim // num_heads, rope
        self.W_query = nn.Linear(dim, dim, bias=False)
        self.W_key = nn.Linear(dim, num_kv_groups * self.hd, bias=False)
        self.W_value = nn.Linear(dim, num_kv_groups * self.hd, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = norm(self.hd), norm(self.hd)
        cos, sin = rope.compute_rope_params(self.hd, context_length=ctx)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.reset_cache()

    def reset_cache(self):
        self.cache_k = self.cache_v = None

    def forward(self, x, use_cache=False):
        b, t, d = x.shape
        q = self.q_norm(self.W_query(x).view(b, t, self.h, self.hd).transpose(1, 2))
        k = self.k_norm(self.W_key(x).view(b, t, self.g, self.hd).transpose(1, 2))
        v = self.W_value(x).view(b, t, self.g, self.hd).transpose(1, 2)
        past = self.cache_k.shape[2] if use_cache and self.cache_k is not None else 0
        q = self.rope.apply_rope(q, self.cos, self.sin, offset=past)
        k = self.rope.apply_rope(k, self.cos, self.sin, offset=past)
        if use_cache:
            if past:
                k, v = torch.cat([self.cache_k, k], 2), torch.cat([self.cache_v, v], 2)
            self.cache_k, self.cache_v = k, v
        k, v = (z.repeat_interleave(self.h // self.g, dim=1) for z in (k, v))
        if past:
            mask = torch.ones(t, past + t, dtype=torch.bool, device=x.device).tril(past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # the fused kernel needs no mask tensor
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


def build(vocab, parts):
    rope, b2 = parts("b1_rope"), parts("b2_block")
    dim = 192
    return GPT(vocab, dim, 4, 8, 128, pos="rope", norm=b2.RMSNorm,
               attn=lambda i: RoPEGroupedAttention(dim, 8, 2, rope, b2.RMSNorm), ff=lambda i: b2.FeedForward(dim, 576))


def optimizers(model, parts):
    c6 = parts("c6_muon")
    hidden, rest = c6.split_params(model)
    return [c6.Muon(hidden, lr=1e-2), torch.optim.AdamW(rest, lr=3e-3, weight_decay=0.05, betas=(0.9, 0.95))]


def lr_scale(t):
    if t < 0.04:
        return max(0.02, t / 0.04)
    return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * (t - 0.04) / 0.96))
