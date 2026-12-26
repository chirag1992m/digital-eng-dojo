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
        b, num_tokens, _ = x.shape
        split = lambda z: z.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries, keys, values = split(self.W_query(x)), split(self.W_key(x)), split(self.W_value(x))

        start = 0
        if use_cache:
            # TODO 1: append the new keys and values to the cache, and attend over everything stored
            # TODO 2: start = position of the first new token. Keep self.ptr_current_pos up to date.
            pass

        # Rows are the new queries, columns are all keys so far
        mask = self.mask[start:start + num_tokens, :keys.shape[2]]
        attn_scores = (queries @ keys.transpose(2, 3)).masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)
        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context)


@torch.no_grad()
def generate(model, idx, max_new_tokens):
    """Greedy decoding with the cache: one pass over the prompt, then one token per pass."""
    model.eval()
    model.reset_cache()
    # TODO 3: feed the prompt once, then feed only the newest token
    raise NotImplementedError
