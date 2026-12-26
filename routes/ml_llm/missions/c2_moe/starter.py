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
        """x: (b, t, dim) -> (b, t, dim). Sets self.aux_loss (scalar, with grad) and self.load (num_experts,)."""
        b, t, _ = x.shape
        x_flat = x.reshape(b * t, self.dim)
        scores = self.gate(x_flat)  # (b * t, num_experts)
        # TODO 1: top-k FIRST, then softmax over the k winners only:
        #         topk_scores, topk_idx: (b * t, top_k);  topk_probs: (b * t, top_k), rows sum to 1
        raise NotImplementedError

        out = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            # TODO 2: rows, slots = (topk_idx == e).nonzero(as_tuple=True)  # both 1-D: (n_e,)
            #         Skip if rows.numel() == 0; gather h = x_flat[rows], run SwiGLU expert e,
            #         scale by topk_probs[rows, slots, None], and add into out via index_add_
            pass

        # Switch-style balancing: load f_i (hard slot share, max 1/top_k) has no gradient;
        # importance P_i (mean FULL softmax over all num_experts) carries the gradient to self.gate.
        # TODO 3: load (num_experts,), importance (num_experts,) [do NOT detach],
        #         self.aux_loss = num_experts * (load * importance).sum(), self.load = load.detach()
        return out.view(b, t, self.dim)
