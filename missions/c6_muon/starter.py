import torch


def newton_schulz(G, steps=5):
    """Push every singular value of G towards 1 with matrix products only (no SVD)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    # TODO 1: normalise, then iterate `steps` times

    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-2, momentum=0.95, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                # TODO 2: update the momentum buffer, Nesterov, newton_schulz, weight decay, then the step
                raise NotImplementedError


def split_params(model):
    """Muon gets the hidden weight matrices. Embeddings, the output head, biases and norms go to AdamW."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        hidden = False  # TODO 3
        (muon if hidden else adamw).append(p)
    return muon, adamw
