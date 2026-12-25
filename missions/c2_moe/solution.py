import torch
import torch.nn as nn
import torch.nn.functional as F


class MoEFeedForward(nn.Module):
    def __init__(self, dim, hidden, num_experts, top_k):
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(dim, num_experts, bias=False)
        # SwiGLU experts: fc3(silu(fc1(x)) * fc2(x))
        self.fc1 = nn.ModuleList(nn.Linear(dim, hidden, bias=False) for _ in range(num_experts))
        self.fc2 = nn.ModuleList(nn.Linear(dim, hidden, bias=False) for _ in range(num_experts))
        self.fc3 = nn.ModuleList(nn.Linear(hidden, dim, bias=False) for _ in range(num_experts))
        self.aux_loss = None   # load-balancing loss of the last forward pass
        self.load = None       # share of token slots each expert received, sums to 1

    def forward(self, x):
        b, t, _ = x.shape
        x_flat = x.reshape(b * t, self.dim)
        scores = self.gate(x_flat)
        topk_scores, topk_idx = scores.topk(self.top_k, dim=-1)
        topk_probs = topk_scores.softmax(dim=-1)

        out = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            rows, slots = (topk_idx == e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            h = x_flat[rows]
            h = self.fc3[e](F.silu(self.fc1[e](h)) * self.fc2[e](h))
            out.index_add_(0, rows, (h * topk_probs[rows, slots, None]).to(out.dtype))

        # Switch-style balancing: load f_i has no gradient, the mean probability P_i does.
        # The product is smallest (=1) when both are uniform.
        load = F.one_hot(topk_idx, self.num_experts).float().sum(1).mean(0) / self.top_k
        importance = scores.float().softmax(dim=-1).mean(0)
        self.aux_loss = self.num_experts * (load * importance).sum()
        self.load = load.detach()
        return out.view(b, t, self.dim)
