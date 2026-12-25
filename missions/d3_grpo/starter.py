import torch


def group_advantages(rewards, group_size):
    """rewards: (num_prompts * group_size,), rollouts of one prompt next to each other."""
    # TODO 1: standardise each rollout against its own group. Add 1e-4 to the std. Same shape as `rewards`.
    raise NotImplementedError


def token_logprobs(logits, tokens):
    """logits (b, t, vocab), tokens (b, t) -> (b, t - 1): log-prob of tokens[:, 1:]."""
    # TODO 2: which position's logits predict tokens[:, 1:]?
    raise NotImplementedError


def grpo_loss(logp, old_logp, advantages, gen_mask, clip=0.2):
    """logp, old_logp, gen_mask: (b, t - 1). gen_mask is 1 for tokens the model generated."""
    # TODO 3: clipped objective, averaged over generated tokens only. Remember the sign: this is minimised.
    raise NotImplementedError
