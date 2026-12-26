import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, latent_dim):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_DKV = nn.Linear(d_in, latent_dim, bias=False)  # down: one latent for keys and values
        self.W_UK = nn.Linear(latent_dim, d_out, bias=False)  # up: latent -> keys of every head
        self.W_UV = nn.Linear(latent_dim, d_out, bias=False)  # up: latent -> values of every head
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.cache_c = None

    def reset_cache(self):
        self.cache_c = None

    def _heads(self, x):
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, use_cache=False):
        b, num_tokens, _ = x.shape
        queries = self._heads(self.W_query(x))

        latent = self.W_DKV(x)
        if use_cache:
            if self.cache_c is not None:
                latent = torch.cat([self.cache_c, latent], dim=1)
            self.cache_c = latent

        keys = self._heads(self.W_UK(latent))
        values = self._heads(self.W_UV(latent))

        total = latent.shape[1]
        mask = torch.ones(num_tokens, total, dtype=torch.bool, device=x.device).tril(total - num_tokens)
        context = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        return self.out_proj(context.transpose(1, 2).reshape(b, num_tokens, self.d_out))


def v3_cache_bytes(n_layers, latent_dim, rope_dim, bytes_per_value=2):
    """Cache bytes per token for DeepSeek V3. Its cache holds the latent plus a small separate key that carries RoPE."""
    return n_layers * (latent_dim + rope_dim) * bytes_per_value
