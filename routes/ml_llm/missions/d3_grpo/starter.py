import torch


def group_advantages(rewards, group_size):
    """Standardise each rollout within its own prompt group.
    rewards: (num_prompts * group_size,), adjacent per prompt -> same shape.
    Uses unbiased sample std (denominator G - 1, PyTorch default std(dim=1, keepdim=True)) + 1e-4."""
    # TODO 1: reshape to (-1, group_size), subtract group mean, divide by (unbiased std + 1e-4), flatten back
    raise NotImplementedError


def token_logprobs(logits, tokens):
    """Autoregressive log-probabilities of tokens[:, 1:].
    logits: (b, t, vocab), tokens: (b, t) -> (b, t - 1)."""
    # TODO 2: logits[:, :-1] predicts tokens[:, 1:]; apply log_softmax(-1) and gather
    raise NotImplementedError


def grpo_loss(logp, old_logp, advantages, gen_mask, clip=0.2):
    """Clipped GRPO surrogate loss averaged over generated tokens only.
    logp, old_logp, gen_mask: (b, t - 1). advantages: (b,).
    gen_mask is 1 for tokens the model generated and 0 for prompt/padding."""
    # TODO 3: detach advantages (broadcast to (b, 1)) and old_logp; ratio = exp(logp - old_logp.detach());
    #         objective = min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv);
    #         return -(objective * gen_mask).sum() / gen_mask.sum()
    raise NotImplementedError
