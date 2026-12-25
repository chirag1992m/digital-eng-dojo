import math

import torch
import torch.nn as nn


def make_targets(ids, prompt_lens, total_lens, ignore_index=-100):
    """ids: (b, t) prompt + answer + padding. Returns (inputs, targets), both (b, t - 1).
    Only answer tokens are scored. Everything else in targets is ignore_index."""
    inputs, targets = ids[:, :-1], ids[:, 1:].clone()
    pos = torch.arange(1, ids.shape[1], device=ids.device)  # position in ids of each target
    answer = (pos >= prompt_lens[:, None]) & (pos < total_lens[:, None])
    targets[~answer] = ignore_index
    return inputs, targets


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.scale = alpha / rank

    def forward(self, x):
        return self.scale * (x @ self.A @ self.B)


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def add_lora(model, rank, alpha):
    """Freeze the model, then replace every nn.Linear, at any depth, with LinearWithLoRA."""
    for p in model.parameters():
        p.requires_grad = False
    _replace(model, rank, alpha)


def _replace(module, rank, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, LinearWithLoRA(child, rank, alpha))
        else:
            _replace(child, rank, alpha)
