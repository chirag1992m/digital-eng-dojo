import torch


def residual(p, q):
    """Distribution to sample from after a rejection: max(p - q, 0), renormalised. p, q: (vocab,)."""
    # TODO 1
    raise NotImplementedError


def verify(draft_tokens, draft_probs, target_probs, generator=None):
    """One round of speculative decoding.
    draft_tokens: list of k ints, sampled from draft_probs (k, vocab).
    target_probs: (k + 1, vocab), the target's distributions at the same positions plus one more.
    Returns the list of new tokens: the accepted prefix, then exactly one token chosen by the target."""
    # TODO 2: accept token i with probability min(1, p / q); at the first rejection, sample from the residual and stop
    # TODO 3: if all k survive, one more token is free
    raise NotImplementedError
