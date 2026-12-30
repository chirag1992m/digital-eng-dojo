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
        """h_prev, next_emb: (b, t, dim) -> (b, t, dim).
        Formula: self.block(self.proj(cat([self.norm_h(h_prev), self.norm_e(next_emb)], dim=-1)))."""
        # TODO 1: normalise h_prev and next_emb, concat (b, t, 2*dim), project to (b, t, dim), run self.block
        raise NotImplementedError


def mtp_loss(main_logits, mtp_logits, targets, lam=0.3):
    """main_logits: (b, t, v), targets: (b, t).
    mtp_logits: list of D tensors where 1-based depth k (mtp_logits[k-1]) has shape (b, t - k, v)
    and aligns with targets[:, k:].
    Returns CE(main_logits, targets) + (lam / D) * sum_{k=1..D} CE(mtp_logits[k-1], targets[:, k:]).
    If mtp_logits is empty or lam == 0, return main CE directly."""
    # TODO 2: compute main CE loss in float32, plus lam * mean(extra CE losses over depths k = 1..D)
    raise NotImplementedError


@torch.no_grad()
def mtp_step(model, idx, h_last, t1):
    """One lossless speculative decode round using model.mtp[0].
    idx: (1, L) prefix already in context.
    h_last: (1, 1, dim) backbone hidden state after idx.
    t1: (1, 1) greedy token already chosen after idx.
    Verification slice map on cand = cat([idx, t1, t2], dim=1)[:, -model.ctx:]:
      pos -3: idx[-1]  |  pos -2: t1 -> predicts verified_t2, state h_new[:, -2:-1]
                       |  pos -1: t2 -> predicts t3,          state h_new[:, -1:]
    Returns (emitted_tokens, next_h_last, next_t1, accepted_bool):
      - emitted_tokens: (1, 2) if t2 was accepted ([t1, t2]), else (1, 1) ([t1]).
      - next_h_last: (1, 1, dim) hidden state right after emitted_tokens.
      - next_t1: (1, 1) exact greedy token right after emitted_tokens.
      - accepted_bool: True iff the backbone agreed with the drafted t2.
    """
    # TODO 3:
    # 1. Draft t2 using model.mtp[0](h_last, model.tok_emb(t1)) -> model.out_head(model.final_norm(...))
    # 2. Run one backbone pass on torch.cat([idx, t1, t2], dim=1)[:, -model.ctx:] via model.backbone_and_logits(...)
    # 3. Compare verified_t2 = logits_new[:, -2].argmax(-1, keepdim=True) against t2
    # 4. Return (cat([t1, t2], dim=1), h_new[:, -1:], logits_new[:, -1].argmax(-1, keepdim=True), True) if equal,
    #    else (t1, h_new[:, -2:-1], verified_t2, False)
    raise NotImplementedError
