import torch


def residual(p, q):
    """Distribution to sample from after a rejection: max(p - q, 0), renormalised. p, q: (vocab,)."""
    r = (p - q).clamp_min(0)
    total = r.sum()
    return r / total if total > 0 else p


def verify(draft_tokens, draft_probs, target_probs, generator=None):
    """One round of speculative decoding.
    draft_tokens: list of k ints, sampled from draft_probs (k, vocab).
    target_probs: (k + 1, vocab), the target's distributions at the same positions plus one more.
    Returns the list of new tokens: the accepted prefix, then exactly one token chosen by the target."""
    k = len(draft_tokens)
    u = torch.rand(k, generator=generator)
    for i, t in enumerate(draft_tokens):
        if u[i] * draft_probs[i, t] >= target_probs[i, t]:  # accept with probability min(1, p / q)
            fix = residual(target_probs[i], draft_probs[i])
            return draft_tokens[:i] + [int(torch.multinomial(fix, 1, generator=generator))]
    return draft_tokens + [int(torch.multinomial(target_probs[k], 1, generator=generator))]
