import torch


def group_advantages(rewards, group_size):
    """rewards: (num_prompts * group_size,), rollouts of one prompt next to each other."""
    r = rewards.view(-1, group_size)
    adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-4)
    return adv.view(-1)


def token_logprobs(logits, tokens):
    """logits (b, t, vocab), tokens (b, t) -> (b, t - 1): log-prob of tokens[:, 1:]."""
    logprobs = torch.log_softmax(logits, dim=-1)[:, 1:]
    return logprobs.gather(-1, tokens[:, 1:].unsqueeze(-1)).squeeze(-1)


def grpo_loss(logp, old_logp, advantages, gen_mask, clip=0.2):
    """logp, old_logp, gen_mask: (b, t - 1); advantages: (b,).
    gen_mask is 1 for tokens the model generated and 0 for prompt/padding."""
    adv = advantages.detach().unsqueeze(1)
    ratio = torch.exp(logp - old_logp.detach())
    objective = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    return -objective.mean()
