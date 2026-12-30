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
        # TODO 1: self.W_key and self.W_value (d_in -> num_kv_groups * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.cache_k = self.cache_v = None

    def reset_cache(self):
        self.cache_k = self.cache_v = None

    def forward(self, x, use_cache=False):
        """x: (b, num_tokens, d_in) -> (b, num_tokens, d_out).
        Stores grouped K, V of shape (b, num_kv_groups, T_total, head_dim) BEFORE expanding to num_heads.
        """
        b, num_tokens, _ = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        # TODO 2: project and split keys, values -> (b, num_kv_groups, num_tokens, head_dim)

        if use_cache:
            # TODO 3: cat [self.cache_k, keys] along dim=2 (if cache is not None), then store (b, G, T_total, head_dim)
            pass

        # TODO 4: expand dim=1 from num_kv_groups -> num_heads via repeat_interleave(group_size, dim=1)

        # SDPA bool attn_mask uses True = ATTEND (lower-triangular tril, opposite of masked_fill's True = block)
        mask = torch.ones(num_tokens, keys.shape[2], dtype=torch.bool, device=x.device).tril(keys.shape[2] - num_tokens)
        context = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        return self.out_proj(context.transpose(1, 2).reshape(b, num_tokens, self.d_out))
