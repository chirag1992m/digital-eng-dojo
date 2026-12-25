import torch
import torch.nn.functional as F


def hard_label_loss(student_logits, targets):
    """Cross-entropy with the token that was written. logits (b, t, vocab), targets (b, t)."""
    return F.cross_entropy(student_logits.flatten(0, 1), targets.flatten())


def forward_kl(student_logits, teacher_logits, temperature=1.0):
    """KL(teacher || student), mean over tokens, both softened, scaled by temperature ** 2."""
    t = torch.log_softmax(teacher_logits.detach() / temperature, dim=-1)
    s = torch.log_softmax(student_logits / temperature, dim=-1)
    return (t.exp() * (t - s)).sum(-1).mean() * temperature**2


def reverse_kl(student_logits, teacher_logits):
    """KL(student || teacher), mean over tokens."""
    t = torch.log_softmax(teacher_logits.detach(), dim=-1)
    s = torch.log_softmax(student_logits, dim=-1)
    return (s.exp() * (s - t)).sum(-1).mean()
