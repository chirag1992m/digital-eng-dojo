from collections import Counter

import torch


def scale_logits(logits, temperature):
    """(b, vocab) -> probabilities at this temperature."""
    return torch.softmax(logits / temperature, dim=-1)


def top_p_filter(probas, top_p):
    """Keep the smallest set of tokens whose probability mass reaches top_p. (b, vocab) -> (b, vocab), rows sum to 1."""
    sorted_probas, sorted_idx = torch.sort(probas, dim=1, descending=True)
    before = torch.cumsum(sorted_probas, dim=1) - sorted_probas  # mass in front of each token
    keep = before < top_p
    keep[:, 0] = True
    kept = torch.where(keep, sorted_probas, torch.zeros_like(sorted_probas))
    filtered = torch.zeros_like(probas).scatter(1, sorted_idx, kept)
    return filtered / filtered.sum(dim=1, keepdim=True)


def majority_vote(answers):
    """answers: list of int or None (no parsable answer). Ties go to the answer seen first. None if nothing parsed."""
    counts = Counter(a for a in answers if a is not None)
    return counts.most_common(1)[0][0] if counts else None
