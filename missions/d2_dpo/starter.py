import torch
import torch.nn.functional as F


def compute_logprobs(logits, labels, answer_mask):
    """Sum of the log-probs of the answer tokens. logits (b, t, vocab), labels and answer_mask (b, t) -> (b,)."""
    # TODO 1: align logits with the next token, gather, mask, sum
    raise NotImplementedError


def compute_dpo_loss(model_chosen, model_rejected, ref_chosen, ref_rejected, beta=0.1):
    """All inputs (b,). Returns (loss, mean implicit reward of chosen, mean implicit reward of rejected)."""
    # TODO 2: the preference logit is the policy's log-ratio minus the reference's
    # TODO 3: implicit reward of an answer = log-prob under the policy minus log-prob under the reference (detached)
    raise NotImplementedError
