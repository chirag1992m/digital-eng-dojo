import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.out_proj = nn.Linear(d_out, d_out)
        # 1 above the diagonal: the positions a token must not see
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        """x: (b, T, d_in) -> output: (b, T, d_out) with causal multi-head attention."""
        b, num_tokens, _ = x.shape
        queries, keys, values = self.W_query(x), self.W_key(x), self.W_value(x)

        # TODO 1: split queries, keys and values from (b, T, d_out) -> (b, num_heads, T, head_dim)
        #         using .view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # TODO 2: scores = queries @ keys.transpose(2, 3)            -> (b, num_heads, T, T)
        #         mask = self.mask[:num_tokens, :num_tokens].bool()  (True = block future j > i)
        #         mask with -torch.inf, divide by self.head_dim**0.5, softmax(dim=-1)

        # TODO 3: context = attn_weights @ values                    -> (b, num_heads, T, head_dim)
        #         merge heads: .transpose(1, 2).reshape(b, num_tokens, self.d_out), then self.out_proj
        raise NotImplementedError
