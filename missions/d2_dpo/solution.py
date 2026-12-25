import torch
import torch.nn.functional as F


def compute_logprobs(logits, labels, answer_mask):
    """Sum of the log-probs of the answer tokens. logits (b, t, vocab), labels and answer_mask (b, t) -> (b,)."""
    labels, mask = labels[:, 1:], answer_mask[:, 1:]
    logprobs = F.log_softmax(logits[:, :-1], dim=-1)
    selected = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (selected * mask).sum(-1)


def compute_dpo_loss(model_chosen, model_rejected, ref_chosen, ref_rejected, beta=0.1):
    """All inputs (b,). Returns (loss, mean implicit reward of chosen, mean implicit reward of rejected)."""
    model_logratios = model_chosen - model_rejected
    ref_logratios = ref_chosen - ref_rejected
    loss = -F.logsigmoid(beta * (model_logratios - ref_logratios)).mean()
    chosen_rewards = (model_chosen - ref_chosen).detach().mean()
    rejected_rewards = (model_rejected - ref_rejected).detach().mean()
    return loss, chosen_rewards, rejected_rewards
