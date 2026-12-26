"""Speculative decoding runs fast and raises no error, yet its logits drift and its distribution is biased. Two bugs."""
import torch
from lab.cached import rollback


def residual(p, q):
    """Normalised positive part of p - q. p, q: (vocab,) -> (vocab,)."""
    r = (p - q).clamp_min(0)
    total = r.sum()
    return r / total if total > 0 else p


def verify(draft_tokens, draft_probs, target_probs, generator=None):
    """Accept a prefix of draft_tokens, then sample one correction or bonus token.
    draft_tokens: list[int] of length k; draft_probs: (k, vocab); target_probs: (k + 1, vocab)."""
    k = len(draft_tokens)
    u = torch.rand(k, generator=generator)
    for i, t in enumerate(draft_tokens):
        if u[i] * draft_probs[i, t] >= target_probs[i, t]:
            fix = target_probs[i]
            return draft_tokens[:i] + [int(torch.multinomial(fix, 1, generator=generator))]
    return list(draft_tokens) + [int(torch.multinomial(target_probs[k], 1, generator=generator))]


@torch.inference_mode()
def speculative_generate(target, draft, start, n, temp, k, gen, cpu, on_round=None):
    """Generate at least `n` tokens into `target` and `draft` using KV caches.
    start: (1, P) int token tensor; returns seq: list[int].
    Optional `on_round(seq, accepted, drafted)` is called after each round."""
    dev, seq = start.device, start[0].tolist()
    target.reset_cache()
    draft.reset_cache()
    P = len(seq)
    while len(seq) - P < n:
        kk = min(k, target.ctx - target.current_pos - 2)
        if kk < 1:
            break
        x = torch.tensor([seq[draft.current_pos:]], device=dev)
        toks, qs = [], []
        for _ in range(kk):
            q = torch.softmax(draft(x, use_cache=True)[:, -1].float() / temp, -1)
            x = torch.multinomial(q, 1, generator=gen)
            toks.append(x)
            qs.append(q)
        toks = torch.cat(toks, 1)
        prefix = seq[target.current_pos:] if target.current_pos < len(seq) else seq[-1:]
        inp = torch.cat([torch.tensor([prefix], device=dev), toks], 1)
        p = torch.softmax(target(inp, use_cache=True)[0, -kk - 1:].float() / temp, -1)
        both = torch.cat([toks.float().T, torch.cat(qs), p[:-1]], 1).cpu()
        last = p[-1:].cpu()
        new = verify(both[:, 0].long().tolist(), both[:, 1:1 + p.shape[1]], torch.cat([both[:, 1 + p.shape[1]:], last]), cpu)
        seq += new
        rollback(draft, min(draft.current_pos, len(seq) - 1))
        if on_round is not None:
            on_round(seq, len(new) - 1, kk)
    return seq
