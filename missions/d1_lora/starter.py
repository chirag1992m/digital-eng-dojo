import math

import torch
import torch.nn as nn


def make_targets(ids, prompt_lens, total_lens, ignore_index=-100):
    """ids: (b, t) prompt + answer + padding. Returns (inputs, targets), both (b, t - 1).
    Only answer tokens are scored. Everything else in targets is ignore_index."""
    inputs, targets = ids[:, :-1], ids[:, 1:].clone()
    # TODO 1: which entries of `targets` are answer tokens? prompt_lens and total_lens have shape (b,).
    raise NotImplementedError


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        # TODO 2: A (in_dim, rank) and B (rank, out_dim). One of them starts at zero.
        raise NotImplementedError

    def forward(self, x):
        # TODO 3: scaled by alpha / rank
        raise NotImplementedError


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def add_lora(model, rank, alpha):
    """Freeze the model, then replace every nn.Linear, at any depth, with LinearWithLoRA."""
    # TODO 4: model.named_children() and setattr. Mind the order of freezing and replacing.
    raise NotImplementedError
