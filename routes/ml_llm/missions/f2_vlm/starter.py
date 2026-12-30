import torch
import torch.nn as nn


class Projector(nn.Module):
    """Two-layer MLP projector (as in LLaVA 1.5): (b, n, vision_dim) -> (b, n, text_dim).
    Architecture: Linear(vision_dim, text_dim) -> GELU -> Linear(text_dim, text_dim)."""

    def __init__(self, vision_dim, text_dim):
        super().__init__()
        # TODO 1: build the 2-layer MLP with hidden width text_dim and nn.GELU() in between

    def forward(self, features):
        raise NotImplementedError


def merge(word_vectors, image_vectors, ids, image_token):
    """Replace placeholder positions with image vectors, in order, per row.
    word_vectors: (b, t, d), image_vectors: (b, n, d), ids: (b, t) with exactly n placeholders per row.
    Returns a new tensor (b, t, d) without mutating word_vectors and preserving gradients on image_vectors."""
    # TODO 2:
    #   1. hole = ids == image_token
    #   2. assert (hole.sum(1) == image_vectors.shape[1]).all()  (per-row check prevents cross-row leak!)
    #   3. out = word_vectors.clone(); assign flattened image_vectors.to(out.dtype) into out[hole]
    raise NotImplementedError


def answer_targets(ids, answer_start, ignore_index=-100):
    """Next-token targets (b, t - 1) scoring only answer tokens (ids[:, answer_start:] onwards).
    Target index j predicts ids[:, j + 1], so indices < answer_start - 1 get ignore_index.
    Must not mutate ids in place."""
    # TODO 3: clone ids[:, 1:] and mask targets[:, :answer_start - 1] = ignore_index
    raise NotImplementedError
