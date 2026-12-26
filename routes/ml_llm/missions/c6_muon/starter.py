import torch


def newton_schulz(G, steps=5):
    """Push every singular value of 2-D matrix G toward 1 via U p(Sigma) V^T without SVD.
    Normalises by Frobenius norm (||X||_F + 1e-7 >= sigma_max), then iterates:
      A = X @ X.T;  X = a * X + (b * A + c * A @ A) @ X."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    # TODO 1: X = X / (X.norm() + 1e-7), then iterate `steps` times with A = X @ X.T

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
                # TODO 2:
                # 1. Nesterov EMA: buf.lerp_(p.grad, 1 - mu), then update = p.grad.lerp(buf, mu)
                # 2. Orthogonalise: update = newton_schulz(update, group["ns_steps"])
                # 3. Decoupled weight decay: p.mul_(1 - lr * group["weight_decay"])
                # 4. Aspect-ratio scaled step: p.add_(update, alpha=-lr * max(1, rows / cols) ** 0.5)
                raise NotImplementedError


def split_params(model):
    """Muon gets hidden 2-D weight matrices (ndim == 2 and neither 'emb' nor 'head' in name).
    Embeddings, the output head, norms, and 1-D biases go to AdamW."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        hidden = False  # TODO 3: p.ndim == 2 and "emb" not in name and "head" not in name
        (muon if hidden else adamw).append(p)
    return muon, adamw
