import torch
import torch.nn.functional as F


def compute_logprobs(logits, labels, answer_mask):
    """Sum of token log-probs over answer positions.
    logits: (b, t, vocab), labels: (b, t), answer_mask: (b, t) -> (b,).
    Position j of logits predicts labels[:, j + 1]; shift answer_mask to answer_mask[:, 1:] too."""
    # TODO 1: log_softmax(logits[:, :-1], dim=-1), gather labels[:, 1:], multiply by answer_mask[:, 1:], sum(-1)
    raise NotImplementedError


def compute_dpo_loss(model_chosen, model_rejected, ref_chosen, ref_rejected, beta=0.1):
    """All inputs: (b,). Returns (loss, chosen_rewards, rejected_rewards) as scalar tensors.
    loss = -F.logsigmoid(beta * ((model_chosen - model_rejected) - (ref_chosen - ref_rejected))).mean().
    Implicit rewards use the no-beta convention: (model_x - ref_x).detach().mean()."""
    # TODO 2: compute model_logratios, ref_logratios, and DPO loss
    # TODO 3: compute detached mean implicit rewards (chosen and rejected) without multiplying by beta
    raise NotImplementedError
