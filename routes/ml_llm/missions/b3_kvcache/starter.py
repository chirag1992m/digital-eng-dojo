import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out, self.num_heads, self.head_dim = d_out, num_heads, d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.out_proj = nn.Linear(d_out, d_out)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1).bool(), persistent=False)
        self.reset_cache()

    def reset_cache(self):
        self.cache_k = self.cache_v = None
        self.ptr_current_pos = 0

    def forward(self, x, use_cache=False):
        """x: (b, num_tokens, d_in) -> (b, num_tokens, d_out).
        With use_cache=True, keys/values grow along dim=2 to (b, num_heads, T_total, head_dim).
        """
        b, num_tokens, _ = x.shape
        split = lambda z: z.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries, keys, values = split(self.W_query(x)), split(self.W_key(x)), split(self.W_value(x))

        start = 0
        if use_cache:
            # TODO 1: if self.cache_k is not None, cat [cache, new] along dim=2; update self.cache_k, self.cache_v
            # TODO 2: start = self.ptr_current_pos (cached tokens before this call), then self.ptr_current_pos += num_tokens
            pass

        # Rows are the new queries [start .. start+num_tokens-1], cols are all keys [0 .. T_total-1]
        # self.mask is bool with True = block (upper triangle j > i)
        mask = self.mask[start:start + num_tokens, :keys.shape[2]]
        attn_scores = (queries @ keys.transpose(2, 3)).masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)
        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context)


@torch.no_grad()
def generate(model, idx, max_new_tokens):
    """Greedy decoding with the cache.
    - idx: (b, T_p) prompt token IDs -> returns (b, T_p + max_new_tokens).
    - Run 1 prefill call model(idx, use_cache=True), then for each new token pick argmax on logits[:, -1],
      append next_idx of shape (b, 1) to idx, and feed only next_idx (b, 1) on subsequent calls.
    """
    model.eval()
    model.reset_cache()
    # TODO 3: prefill once with idx, then loop max_new_tokens times feeding only next_idx (b, 1)
    raise NotImplementedError
