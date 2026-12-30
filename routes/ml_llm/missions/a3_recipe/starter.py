import math
import torch


def lr_at(step, total_steps, peak_lr, warmup_steps, initial_lr=1e-5, min_lr=1e-5):
    """Linear warmup from initial_lr to peak_lr, then cosine decay down to min_lr.
    - step < warmup_steps:  initial_lr + step * (peak_lr - initial_lr) / warmup_steps
    - step >= warmup_steps: min_lr + (peak_lr - min_lr) * 0.5 * (1 + cos(pi * progress))
      where progress = (step - warmup_steps) / (total_steps - warmup_steps).
    """
    # TODO 1: reach peak_lr at step == warmup_steps and min_lr at step == total_steps
    raise NotImplementedError


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    """Scale all gradients together so their global L2 norm is at most max_norm.
    Formula: total = sqrt(sum(g.pow(2).sum() for g in grads)); scale = max_norm / (total + 1e-6).
    If scale < 1, multiply every gradient in place by scale. Return `total` (the norm before clipping).
    """
    grads = [p.grad for p in params if p.grad is not None]
    # TODO 2: compute one global L2 norm over all tensors, scale in place only if scale < 1, return total
    raise NotImplementedError


def param_groups(model, weight_decay):
    """Split trainable parameters (p.requires_grad) into two optimizer groups:
    - p.dim() >= 2 (matrices): weight_decay
    - p.dim() <  2 (1-D biases and norm scales): 0.0
    Returns [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}].
    """
    # TODO 3: build and return the two parameter-group dicts
    raise NotImplementedError
