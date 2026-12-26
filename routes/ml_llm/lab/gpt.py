"""The host model: a small GPT whose parts can be swapped, so an experiment changes exactly one thing.

Attention contract, the same as in the LLMs-from-scratch bonus scripts:
    module(x) -> (batch, tokens, dim)
    module(x, use_cache=True) plus module.reset_cache()      only if it supports a KV cache
A block may set `aux_loss` on itself or on a child (used by MoE); GPT.aux() adds them up.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FastAttention(nn.Module):
    """Baseline causal attention using PyTorch's fused kernel."""

    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden=None):
        super().__init__()
        hidden = hidden or 4 * dim
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, dim, attn, ff, norm):
        super().__init__()
        self.norm1, self.norm2 = norm(dim), norm(dim)
        self.att, self.ff = attn, ff

    def forward(self, x, use_cache=False):
        h = self.norm1(x)
        x = x + (self.att(h, use_cache=True) if use_cache else self.att(h))
        return x + self.ff(self.norm2(x))


class GPT(nn.Module):
    """attn and ff are factories called with the layer index."""

    def __init__(self, vocab, dim=256, n_layers=4, n_heads=8, ctx=128, attn=None, ff=None, norm=nn.LayerNorm, pos="learned"):
        super().__init__()
        self.ctx, self.vocab, self.dim = ctx, vocab, dim
        self.tok_emb = nn.Embedding(vocab, dim)
        self.pos_emb = nn.Embedding(ctx, dim) if pos == "learned" else None
        attn = attn or (lambda i: FastAttention(dim, n_heads))
        ff = ff or (lambda i: FeedForward(dim))
        self.blocks = nn.ModuleList(Block(dim, attn(i), ff(i), norm) for i in range(n_layers))
        self.final_norm = norm(dim)
        self.out_head = nn.Linear(dim, vocab, bias=False)
        self.current_pos = 0
        for p in self.modules():
            if isinstance(p, (nn.Linear, nn.Embedding)):
                nn.init.normal_(p.weight, std=0.02)
                if getattr(p, "bias", None) is not None:
                    nn.init.zeros_(p.bias)

    def forward(self, idx, use_cache=False):
        b, t = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            start = self.current_pos if use_cache else 0
            x = x + self.pos_emb(torch.arange(start, start + t, device=idx.device))
        if use_cache:
            self.current_pos += t
        for blk in self.blocks:
            x = blk(x, use_cache)
        return self.out_head(self.final_norm(x))

    def reset_cache(self):
        self.current_pos = 0
        for m in self.modules():
            if m is not self and hasattr(m, "reset_cache"):
                m.reset_cache()

    def aux(self):
        losses = [m.aux_loss for m in self.modules() if getattr(m, "aux_loss", None) is not None]
        return sum(losses) if losses else 0.0

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
