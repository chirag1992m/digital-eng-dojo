import torch


def residual(p, q):
    """Normalised positive gap max(p - q, 0) / Z to sample from after a rejection.
    p, q: (vocab,) -> (vocab,). If total == 0 (when p == q), return p directly to avoid 0 / 0."""
    # TODO 1: r = (p - q).clamp_min(0); total = r.sum(); return r / total if total > 0 else p
    raise NotImplementedError


def verify(draft_tokens, draft_probs, target_probs, generator=None):
    """One round of speculative decoding (Leviathan et al., Algorithm 1).
    draft_tokens: list of k ints, sampled from draft_probs: (k, vocab).
    target_probs: (k + 1, vocab) — rows 0..k-1 verify the k drafts; row k supplies a free bonus token.
    Returns list[int]: accepted prefix plus 1 correction (on rejection) or bonus (if all k survive).
    Pass generator=generator to torch.rand and torch.multinomial."""
    # TODO 2: draw u = torch.rand(k, generator=generator); reject at first i where u[i] * q[i, t] >= p[i, t]
    #         and return draft_tokens[:i] + [sample from residual(target_probs[i], draft_probs[i])]
    # TODO 3: if all k drafts survive, return draft_tokens + [sample from target_probs[k]]
    raise NotImplementedError
