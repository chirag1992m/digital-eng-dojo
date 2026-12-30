import math

import torch
import torch.nn as nn


def make_targets(ids, prompt_lens, total_lens, ignore_index=-100):
    """Build shifted SFT inputs and answer-only targets without mutating `ids`.
    ids: (b, t) prompt + answer + padding.
    prompt_lens, total_lens: (b,).
    Returns (inputs, targets), both (b, t - 1).
    targets[:, j] holds ids[:, j + 1]; keep it iff prompt_len <= j + 1 < total_len,
    and set everything else (prompt and padding) to ignore_index."""
    inputs, targets = ids[:, :-1], ids[:, 1:].clone()
    # TODO 1: build pos = arange(1, t) on ids.device; mask positions outside [prompt_len, total_len) to ignore_index
    raise NotImplementedError


class LoRALayer(nn.Module):
    """Low-rank adapter computing (alpha / rank) * (x @ A @ B)."""

    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        # TODO 2: A: nn.Parameter of shape (in_dim, rank) with kaiming_uniform_(A, a=math.sqrt(5))
        #         B: nn.Parameter of shape (rank, out_dim) initialised to zeros (so Δh = 0 at step 0, ∂L/∂B ≠ 0)
        #         scale: alpha / rank
        raise NotImplementedError

    def forward(self, x):
        # TODO 3: return (alpha / rank) * (x @ A @ B)  (shapes: (..., in_dim) @ (in_dim, r) @ (r, out_dim))
        raise NotImplementedError


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def add_lora(model, rank, alpha):
    """Freeze all existing parameters of `model`, then recursively replace every nn.Linear
    at any nesting depth with LinearWithLoRA(child, rank, alpha)."""
    # TODO 4: freeze first (p.requires_grad = False), then recurse over module.named_children() and setattr
    raise NotImplementedError
