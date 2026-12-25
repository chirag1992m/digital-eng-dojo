import math
import torch


def lr_at(step, total_steps, peak_lr, warmup_steps, initial_lr=1e-5, min_lr=1e-5):
    """Linear warmup from initial_lr to peak_lr, then a cosine down to min_lr."""
    # TODO 1: the warmup ends at exactly peak_lr when step == warmup_steps, the cosine at min_lr when step == total_steps
    raise NotImplementedError


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    """Scale all gradients together so that their global L2 norm is at most max_norm. Returns the norm before clipping."""
    grads = [p.grad for p in params if p.grad is not None]
    # TODO 2: one norm over all tensors, one scale for all of them, in place
    raise NotImplementedError


def param_groups(model, weight_decay):
    """Decay matrices only. Biases and norm scales (1-D) get weight decay 0."""
    # TODO 3: two dicts with "params" and "weight_decay"
    raise NotImplementedError
