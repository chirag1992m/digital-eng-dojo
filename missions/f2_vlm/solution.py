import torch
import torch.nn as nn


class Projector(nn.Module):
    """Vision features -> vectors that live where the word embeddings live. Two layers with a GELU, as in LLaVA 1.5."""

    def __init__(self, vision_dim, text_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(vision_dim, text_dim), nn.GELU(), nn.Linear(text_dim, text_dim))

    def forward(self, features):
        return self.net(features)


def merge(word_vectors, image_vectors, ids, image_token):
    """Put the image vectors where `ids` holds the placeholder, in order.
    word_vectors (b, t, d), image_vectors (b, n, d), ids (b, t) with exactly n placeholders per row."""
    hole = ids == image_token
    assert (hole.sum(1) == image_vectors.shape[1]).all(), "placeholders and image vectors do not match"
    out = word_vectors.clone()
    out[hole] = image_vectors.reshape(-1, image_vectors.shape[-1]).to(out.dtype)
    return out


def answer_targets(ids, answer_start, ignore_index=-100):
    """Next-token targets (b, t - 1) that score only the answer, i.e. ids from position `answer_start` on."""
    targets = ids[:, 1:].clone()
    targets[:, :answer_start - 1] = ignore_index
    return targets
