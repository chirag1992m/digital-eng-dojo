import torch
import torch.nn as nn
import torch.nn.functional as F


class SlidingWindowAttention(nn.Module):
    """window=None is a normal global layer. window=W lets each token see itself and the W-1 tokens before it."""

    def __init__(self, d_in, d_out, num_heads, window=None):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.window = window
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.reset_cache()

    def reset_cache(self):
        self.cache_k = self.cache_v = None

    def forward(self, x, use_cache=False):
        b, num_tokens, _ = x.shape
        q, k, v = (w(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
                   for w in (self.W_query, self.W_key, self.W_value))

        if use_cache:
            if self.cache_k is not None:
                k = torch.cat([self.cache_k, k], dim=2)
                v = torch.cat([self.cache_v, v], dim=2)
            # The next token sees itself plus window-1 older ones, so nothing older is ever needed again
            # TODO 1: store only what a later token can still see (everything, if window is None)
            self.cache_k, self.cache_v = k, v

        total = k.shape[2]
        # TODO 2: boolean mask (num_tokens, total), True = may attend. The queries are the last num_tokens positions.
        mask = torch.ones(num_tokens, total, dtype=torch.bool, device=x.device)

        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(context.transpose(1, 2).reshape(b, num_tokens, self.d_out))


def is_global(layer_idx, local_per_global):
    """Gemma-style mix: `local_per_global` window layers, then one global layer, repeated."""
    # TODO 3
    raise NotImplementedError
