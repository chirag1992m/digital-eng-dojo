import torch
import torch.nn.functional as F


def hard_label_loss(student_logits, targets):
    """Cross-entropy with the token that was written.
    student_logits: (b, t, vocab), targets: (b, t) -> scalar mean over all b * t tokens."""
    # TODO 1: flatten (b, t) into one batch dimension and compute F.cross_entropy
    raise NotImplementedError


def forward_kl(student_logits, teacher_logits, temperature=1.0):
    """temperature**2 * KL(p_T^(T) || p_S^(T)), summed over vocab (-1) and averaged over (b, t).
    student_logits, teacher_logits: (b, t, vocab) -> scalar.
    Note: avoid F.kl_div(..., reduction='batchmean') on 3D tensors (it divides by b only, not b * t)."""
    # TODO 2: detach teacher_logits; log_softmax both logits / temperature;
    #         return (t.exp() * (t - s)).sum(-1).mean() * temperature**2
    raise NotImplementedError


def reverse_kl(student_logits, teacher_logits):
    """KL(p_S || p_T) at temperature = 1, summed over vocab (-1) and averaged over (b, t).
    student_logits, teacher_logits: (b, t, vocab) -> scalar."""
    # TODO 3: detach teacher_logits here too! Keep gradients on student_logits;
    #         return (s.exp() * (s - t)).sum(-1).mean()
    raise NotImplementedError
