import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN3_06B = dict(vocab_size=151_936, emb_dim=1024, n_layers=28, n_heads=16, n_kv_groups=8, head_dim=128, hidden_dim=3072, rope_base=1_000_000.0)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dtype) * self.scale


def rope_params(head_dim, base, length, device=None):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    angles = torch.arange(length, device=device).float()[:, None] * inv
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin, offset=0):
    """x: (b, heads, tokens, head_dim). offset: position of the first token."""
    t = x.shape[2]
    cos, sin = cos[offset:offset + t].to(x.dtype), sin[offset:offset + t].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads, self.num_kv_groups, self.head_dim = cfg["n_heads"], cfg["n_kv_groups"], cfg["head_dim"]
        d = cfg["emb_dim"]
        self.W_query = nn.Linear(d, self.num_heads * self.head_dim, bias=False)
        self.W_key = nn.Linear(d, self.num_kv_groups * self.head_dim, bias=False)
        self.W_value = nn.Linear(d, self.num_kv_groups * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.num_heads * self.head_dim, d, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.cache = None  # (keys, values) of the groups

    def forward(self, x, cos, sin, use_cache=False):
        b, t, _ = x.shape
        # TODO 1: project and split into heads. q has num_heads, k and v have num_kv_groups
        # TODO 2: QK-Norm, then RoPE. With a filled cache, the first new token is not at position 0
        # TODO 3: with use_cache, append to self.cache = (k, v), stored before the expansion
        # TODO 4: expand the groups, attend with a causal mask that also covers cached tokens, merge, project
        raise NotImplementedError


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False)

    def forward(self, x):
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att, self.ff = Attention(cfg), FeedForward(cfg)
        self.norm1, self.norm2 = RMSNorm(cfg["emb_dim"]), RMSNorm(cfg["emb_dim"])

    def forward(self, x, cos, sin, use_cache=False):
        x = x + self.att(self.norm1(x), cos, sin, use_cache)
        return x + self.ff(self.norm2(x))


class Qwen3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["n_layers"]))
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.out_head.weight = self.tok_emb.weight  # tied

    def forward(self, idx, use_cache=False):
        cos, sin = rope_params(self.cfg["head_dim"], self.cfg["rope_base"], 4096, idx.device)
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin, use_cache)
        return self.out_head(self.final_norm(x))

    def reset_cache(self):
        for blk in self.blocks:
            blk.att.cache = None


def name_map(n_layers):
    """{our parameter name: name in the Hugging Face file}. Leave out the tied output head."""
    names = {"tok_emb.weight": "model.embed_tokens.weight", "final_norm.scale": "model.norm.weight"}
    # TODO 5: add the 11 tensors of every layer, for example
    # names["blocks.0.att.W_query.weight"] = "model.layers.0.self_attn.q_proj.weight"
    return names
