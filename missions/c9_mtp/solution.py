import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.gpt import Block, FastAttention, FeedForward


class MTPModule(nn.Module):
    """DeepSeek-V3-style sequential MTP head: fuses previous hidden state and next-token embedding."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm_h = nn.LayerNorm(dim)
        self.norm_e = nn.LayerNorm(dim)
        self.proj = nn.Linear(2 * dim, dim, bias=False)
        self.block = Block(dim, FastAttention(dim, heads), FeedForward(dim), nn.LayerNorm)

    def forward(self, h_prev, next_emb):
        """h_prev, next_emb: (b, t, dim) -> (b, t, dim)."""
        fused = self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(next_emb)], dim=-1))
        return self.block(fused)


def mtp_loss(main_logits, mtp_logits, targets, lam=0.3):
    """main_logits (b, t, v), targets (b, t), mtp_logits: list of D tensors where entry k has shape (b, t - k - 1, v).
    Returns main cross-entropy + lam * mean(extra cross-entropies)."""
    main = F.cross_entropy(main_logits.float().flatten(0, 1), targets.flatten())
    if not mtp_logits or lam == 0:
        return main
    extra = 0.0
    for k, lg in enumerate(mtp_logits, start=1):
        extra = extra + F.cross_entropy(lg.float().flatten(0, 1), targets[:, k:].flatten())
    return main + lam * (extra / len(mtp_logits))


@torch.no_grad()
def mtp_step(model, idx, h_last, t1):
    """One lossless speculative decode round using model.mtp[0].
    idx: (1, L) prefix already in context.
    h_last: (1, 1, dim) backbone hidden state after idx.
    t1: (1, 1) greedy token already chosen after idx.
    Returns (emitted_tokens, next_h_last, next_t1, accepted_bool)."""
    h_draft = model.mtp[0](h_last, model.tok_emb(t1))
    t2 = model.out_head(model.final_norm(h_draft))[:, -1].argmax(-1, keepdim=True)

    cand = torch.cat([idx, t1, t2], dim=1)[:, -model.ctx:]
    h_new, logits_new = model.backbone_and_logits(cand)
    verified_t2 = logits_new[:, -2].argmax(-1, keepdim=True)
    if bool((verified_t2 == t2).all()):
        t3 = logits_new[:, -1].argmax(-1, keepdim=True)
        return torch.cat([t1, t2], dim=1), h_new[:, -1:], t3, True
    return t1, h_new[:, -2:-1], verified_t2, False
