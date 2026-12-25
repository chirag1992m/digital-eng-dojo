import math
import torch


def lr_at(step, total_steps, peak_lr, warmup_steps, initial_lr=1e-5, min_lr=1e-5):
    """Linear warmup from initial_lr to peak_lr, then a cosine down to min_lr."""
    if step < warmup_steps:
        return initial_lr + step * (peak_lr - initial_lr) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    """Scale all gradients together so that their global L2 norm is at most max_norm. Returns the norm before clipping."""
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum(g.pow(2).sum() for g in grads))
    scale = max_norm / (total + 1e-6)
    if scale < 1:
        for g in grads:
            g.mul_(scale)
    return total


def param_groups(model, weight_decay):
    """Decay matrices only. Biases and norm scales (1-D) get weight decay 0."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    rest = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]
