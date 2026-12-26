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
        """Score of every past token s for every query token t: (b, t, s). No causal mask here.
        Formula: sum_h (W_w(x)[b,t,h] / sqrt(index_heads)) * ReLU(q[b,t,h] . k[b,s] / sqrt(index_dim))."""
        b, t, _ = x.shape
        q = self.W_q(x).view(b, t, self.index_heads, self.index_dim)
        k = self.W_k(x)  # (b, t, index_dim), shared across all index heads
        # TODO 1: raw = ReLU((q . k) / sqrt(index_dim)) -> (b, t, index_heads, t),
        #         then weighted sum over index_heads using self.W_w(x) / sqrt(index_heads) -> (b, t, t)
        raise NotImplementedError


def topk_mask(scores, k):
    """scores: (b, t, s) with t == s.
    Returns boolean mask (b, t, s), True = attend: top min(k, t) causal keys per query."""
    t = scores.shape[-1]
    causal = torch.ones(t, t, dtype=torch.bool, device=scores.device).tril()
    # TODO 2: mask ~causal to -inf, take topk(min(k, t), dim=-1).indices, scatter True into bool mask,
    #         and intersect (& causal) so early rows (t < k - 1) never pick future -inf ties.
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
        """KL(target || softmax(index_scores)) averaged over (b, t).
        Shapes: index_scores (b, t, s), weights (b, num_heads, t, s), allowed (b, t, s).
        Use target = weights.mean(1).detach(), mask ~allowed with -1e9 before log_softmax(-1),
        and target.clamp_min(1e-9).log() to avoid 0 * (-inf) = NaN."""
        # TODO 3: return (target * (logp - logq)).sum(-1).mean()
        raise NotImplementedError
