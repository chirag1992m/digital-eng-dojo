import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        # TODO 1: divide by the root mean square over the last dim, times self.scale.
        # Compute in float32, return the dtype you were given.
        raise NotImplementedError


class FeedForward(nn.Module):
    """SwiGLU: one branch gates the other, elementwise."""

    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        # TODO 2: fc1 and fc2 go up to hidden_dim, fc3 comes back down. No biases.

    def forward(self, x):
        # TODO 3: SiLU on fc1, times fc2, then fc3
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
        # TODO 4: with qk_norm, one RMSNorm for queries and one for keys. Over which size?

    def split(self, x):
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def qk(self, x):
        """Queries and keys as they enter the dot product: (b, num_heads, t, head_dim)."""
        q, k = self.split(self.W_query(x)), self.split(self.W_key(x))
        # TODO 5: normalise q and k, but not the values
        return q, k

    def forward(self, x):
        b, t, d = x.shape
        q, k = self.qk(x)
        y = F.scaled_dot_product_attention(q, k, self.split(self.W_value(x)), is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))
