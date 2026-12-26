import torch
import torch.nn as nn


class Projector(nn.Module):
    """Vision features -> vectors that live where the word embeddings live. Two layers with a GELU, as in LLaVA 1.5."""

    def __init__(self, vision_dim, text_dim):
        super().__init__()
        # TODO 1

    def forward(self, features):
        raise NotImplementedError


def merge(word_vectors, image_vectors, ids, image_token):
    """Put the image vectors where `ids` holds the placeholder, in order.
    word_vectors (b, t, d), image_vectors (b, n, d), ids (b, t) with exactly n placeholders per row."""
    # TODO 2: do not change word_vectors in place, and fail loudly if the counts do not match
    raise NotImplementedError


def answer_targets(ids, answer_start, ignore_index=-100):
    """Next-token targets (b, t - 1) that score only the answer, i.e. ids from position `answer_start` on."""
    # TODO 3
    raise NotImplementedError
