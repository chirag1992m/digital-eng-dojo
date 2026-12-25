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
        # TODO 1: pick top_k experts per token (topk_idx) and turn their scores into weights (topk_probs)
        raise NotImplementedError

        out = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            # TODO 2: find the tokens that chose expert e, run the expert on them only,
            #         and add the weighted result into `out`
            pass

        # Switch-style balancing: load f_i has no gradient, the mean probability P_i does.
        # The product is smallest (=1) when both are uniform.
        # TODO 3: load (num_experts,), importance (num_experts,), then self.aux_loss and self.load
        return out.view(b, t, self.dim)
