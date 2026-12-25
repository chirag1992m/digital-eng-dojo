import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, num_kv_groups):
        super().__init__()
        assert d_out % num_heads == 0
        assert num_heads % num_kv_groups == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=False)
        # TODO 1: self.W_key and self.W_value (no bias), sized for num_kv_groups heads
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.cache_k = self.cache_v = None

    def reset_cache(self):
        self.cache_k = self.cache_v = None

    def forward(self, x, use_cache=False):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        # TODO 2: keys and values, shape (b, num_kv_groups, num_tokens, head_dim)

        if use_cache:
            # TODO 3: append to self.cache_k / self.cache_v (None at first), and continue with the full sequence
            pass

        # TODO 4: expand to num_heads, so that neighbouring heads share a group

        # Queries sit at the end of the key sequence, so the mask is shifted by the cached length
        mask = torch.ones(num_tokens, keys.shape[2], dtype=torch.bool, device=x.device).tril(keys.shape[2] - num_tokens)
        context = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        return self.out_proj(context.transpose(1, 2).reshape(b, num_tokens, self.d_out))
