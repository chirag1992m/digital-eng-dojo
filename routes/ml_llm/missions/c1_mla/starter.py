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
        """x: (b, num_tokens, d_in) -> (b, num_tokens, d_out). Caches compressed latent c, never K or V."""
        b, num_tokens, _ = x.shape
        queries = self._heads(self.W_query(x))  # (b, num_heads, num_tokens, head_dim)

        # TODO 1: compress x via self.W_DKV -> latent of shape (b, num_tokens, latent_dim).
        #         If use_cache is True: concatenate with self.cache_c along dim=1 (when not None)
        #         and store the concatenated latent back in self.cache_c.

        # TODO 2: rebuild keys = self._heads(self.W_UK(latent)) and values = self._heads(self.W_UV(latent))
        #         from the full (possibly cached) latent -> each has shape (b, num_heads, total, head_dim).
        raise NotImplementedError

        total = latent.shape[1]
        mask = torch.ones(num_tokens, total, dtype=torch.bool, device=x.device).tril(total - num_tokens)
        context = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        return self.out_proj(context.transpose(1, 2).reshape(b, num_tokens, self.d_out))


def v3_cache_bytes(n_layers, latent_dim, rope_dim, bytes_per_value=2):
    """Cache bytes per token for DeepSeek V3: n_layers * (latent_dim + rope_dim) * bytes_per_value.
    No factor of 2 for K/V because both share the latent; rope_dim is a single shared positional key."""
    # TODO 3: return total cached bytes per token across all layers
    raise NotImplementedError
