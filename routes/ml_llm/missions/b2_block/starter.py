import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        """RMSNorm(x) = (x / sqrt(mean(x^2, dim=-1, keepdim=True) + eps)) * scale.
        Square in float32 (avoids float16 overflow), multiply by self.scale, and cast back to x.dtype.
        """
        # TODO 1: divide by the root mean square over the last dim, multiply by self.scale, return x.dtype
        raise NotImplementedError


class FeedForward(nn.Module):
    """SwiGLU: fc3(SiLU(fc1(x)) * fc2(x)), with three bias-free Linear layers."""

    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        # TODO 2: fc1, fc2: emb_dim -> hidden_dim; fc3: hidden_dim -> emb_dim (all bias=False)

    def forward(self, x):
        """x: (..., emb_dim) -> (..., emb_dim)."""
        # TODO 3: F.silu(self.fc1(x)) * self.fc2(x), then self.fc3
        raise NotImplementedError


class Attention(nn.Module):
    def __init__(self, emb_dim, num_heads, qk_norm=True):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, emb_dim // num_heads
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.q_norm = self.k_norm = None
        # TODO 4: if qk_norm, assign two separate RMSNorm(self.head_dim) modules to self.q_norm and self.k_norm

    def split(self, x):
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def qk(self, x):
        """Queries and keys as they enter the dot product: (b, num_heads, t, head_dim)."""
        q, k = self.split(self.W_query(x)), self.split(self.W_key(x))
        # TODO 5: if self.q_norm is not None, apply self.q_norm(q) and self.k_norm(k) (leave V untouched)
        return q, k

    def forward(self, x):
        b, t, d = x.shape
        q, k = self.qk(x)
        y = F.scaled_dot_product_attention(q, k, self.split(self.W_value(x)), is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))
