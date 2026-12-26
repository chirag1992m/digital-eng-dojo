from collections import Counter

import torch


def scale_logits(logits, temperature):
    """(b, vocab) -> probabilities at this temperature."""
    # TODO 1
    raise NotImplementedError


def top_p_filter(probas, top_p):
    """Keep the smallest set of tokens whose probability mass reaches top_p. (b, vocab) -> (b, vocab), rows sum to 1."""
    sorted_probas, sorted_idx = torch.sort(probas, dim=1, descending=True)
    # TODO 2: zero out the tail, put the rest back in the original order, renormalise. Always keep at least one token.
    raise NotImplementedError


def majority_vote(answers):
    """answers: list of int or None (no parsable answer). Ties go to the answer seen first. None if nothing parsed."""
    # TODO 3
    raise NotImplementedError
