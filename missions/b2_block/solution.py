import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()  # squaring in 16 bits loses precision or overflows
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.scale).to(dtype)


class FeedForward(nn.Module):
    """SwiGLU: one branch gates the other, elementwise."""

    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim, hidden_dim, bias=False)  # goes through SiLU
        self.fc2 = nn.Linear(emb_dim, hidden_dim, bias=False)  # stays linear
        self.fc3 = nn.Linear(hidden_dim, emb_dim, bias=False)

    def forward(self, x):
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


class Attention(nn.Module):
    def __init__(self, emb_dim, num_heads, qk_norm=True):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, emb_dim // num_heads
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

    def split(self, x):
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def qk(self, x):
        """Queries and keys as they enter the dot product: (b, num_heads, t, head_dim)."""
        q, k = self.split(self.W_query(x)), self.split(self.W_key(x))
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        return q, k

    def forward(self, x):
        b, t, d = x.shape
        q, k = self.qk(x)
        y = F.scaled_dot_product_attention(q, k, self.split(self.W_value(x)), is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))
