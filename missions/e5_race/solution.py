import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.gpt import GPT

NAME = "reference entry"
NOTE = "5 layers × 192 MQA 6:1 + fused QKV/SwiGLU + F.rms_norm, batch 96, fused AdamW"
BATCH = 96
AUX_WEIGHT = 0.0


class FusedRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.scale, self.eps)


class FusedSwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class FastMQA(nn.Module):
    """Fused-QKV multi-query attention with Flash/SDPA fast path during training."""

    def __init__(self, dim, num_heads, num_kv_groups=1):
        super().__init__()
        self.h, self.g, self.hd = num_heads, num_kv_groups, dim // num_heads
        self.qkv = nn.Linear(dim, (num_heads + 2 * num_kv_groups) * self.hd, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.reset_cache()

    def reset_cache(self):
        self.cache_k = self.cache_v = None

    def forward(self, x, use_cache=False):
        b, t, d = x.shape
        qkv = self.qkv(x)
        q_dim, kv_dim = self.h * self.hd, self.g * self.hd
        q = qkv[..., :q_dim].view(b, t, self.h, self.hd).transpose(1, 2)
        k = qkv[..., q_dim:q_dim + kv_dim].view(b, t, self.g, self.hd).transpose(1, 2)
        v = qkv[..., q_dim + kv_dim:].view(b, t, self.g, self.hd).transpose(1, 2)
        past = 0
        if use_cache:
            if self.cache_k is not None:
                past = self.cache_k.shape[2]
                k, v = torch.cat([self.cache_k, k], 2), torch.cat([self.cache_v, v], 2)
            self.cache_k, self.cache_v = k, v
        if self.g != self.h:
            k = k.expand(b, self.h, k.shape[2], self.hd)
            v = v.expand(b, self.h, v.shape[2], self.hd)
        if past:
            mask = torch.ones(t, past + t, dtype=torch.bool, device=x.device).tril(past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


def build(vocab, parts):
    dim = 192
    # 5 layers × 2 × 1 KV group × 32 head_dim × 2 B = 640 B/token (under 1,024 B); ~1.96M params (under 2M)
    model = GPT(vocab, dim, 5, 6, 128, pos="learned", norm=FusedRMSNorm,
                attn=lambda i: FastMQA(dim, 6, 1), ff=lambda i: FusedSwiGLU(dim, 512))
    model.out_head.weight = model.tok_emb.weight  # tied embeddings save params
    return model


def optimizers(model, parts):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    dev = next(model.parameters()).device.type
    kw = dict(lr=6e-3, betas=(0.9, 0.95), fused=(dev == "cuda"))
    return [torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": other, "weight_decay": 0.0}], **kw)]


def lr_scale(t):
    if t < 0.04:
        return max(0.02, t / 0.04)
    return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * (t - 0.04) / 0.96))
