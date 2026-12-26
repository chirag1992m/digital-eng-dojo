import torch
import torch.nn as nn
import torch.nn.functional as F


class LightningIndexer(nn.Module):
    def __init__(self, d_in, index_heads=4, index_dim=32):
        super().__init__()
        self.index_heads, self.index_dim = index_heads, index_dim
        self.W_q = nn.Linear(d_in, index_heads * index_dim, bias=False)
        self.W_k = nn.Linear(d_in, index_dim, bias=False)  # one key, shared by all index heads
        self.W_w = nn.Linear(d_in, index_heads, bias=False)  # weight of each index head, per query token

    def forward(self, x):
        """Score of every past token s for every query token t: (b, t, s). No causal mask here."""
        b, t, _ = x.shape
        q = self.W_q(x).view(b, t, self.index_heads, self.index_dim)
        k = self.W_k(x)
        # TODO 1: relu of the scaled dot products per index head, then the sum weighted by self.W_w(x)
        raise NotImplementedError


def topk_mask(scores, k):
    """scores: (b, t, s) with t == s. True where token t may attend: the k best-scored tokens that are not in the future."""
    t = scores.shape[-1]
    causal = torch.ones(t, t, dtype=torch.bool, device=scores.device).tril()
    # TODO 2: boolean mask with the k best past tokens per row. Watch the rows with fewer than k candidates.
    raise NotImplementedError


class SparseAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, topk=None):
        super().__init__()
        self.d_out, self.num_heads, self.head_dim = d_out, num_heads, d_out // num_heads
        self.topk = topk  # None: dense attention, used while the indexer warms up
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.indexer = LightningIndexer(d_in)
        self.aux_loss = None

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (w(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
                   for w in (self.W_query, self.W_key, self.W_value))
        attn = (q @ k.transpose(2, 3)).float() / self.head_dim**0.5
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()

        # The indexer reads a detached input: its loss must not reshape the model
        index_scores = self.indexer(x.detach()).float()
        allowed = causal[None] if self.topk is None else topk_mask(index_scores, self.topk)

        weights = attn.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
        self.aux_loss = self.index_loss(index_scores, weights, allowed)
        context = (weights.to(v.dtype) @ v).transpose(1, 2).reshape(b, t, self.d_out)
        return self.out_proj(context)

    @staticmethod
    def index_loss(index_scores, weights, allowed):
        """KL(target || softmax(index_scores)) per token, averaged. target = attention averaged over heads, detached."""
        # TODO 3
        raise NotImplementedError
