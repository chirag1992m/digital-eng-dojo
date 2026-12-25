import torch
import torch.nn.functional as F


def hard_label_loss(student_logits, targets):
    """Cross-entropy with the token that was written. logits (b, t, vocab), targets (b, t)."""
    # TODO 1
    raise NotImplementedError


def forward_kl(student_logits, teacher_logits, temperature=1.0):
    """KL(teacher || student), mean over tokens, both softened, scaled by temperature ** 2."""
    # TODO 2: no gradient into the teacher
    raise NotImplementedError


def reverse_kl(student_logits, teacher_logits):
    """KL(student || teacher), mean over tokens."""
    # TODO 3
    raise NotImplementedError
