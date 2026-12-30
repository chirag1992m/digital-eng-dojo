import math
import numpy as np


def entropy(p, base=2.0):
    """Shannon entropy H(P) = -sum_{p_i > 0} p_i * log_base(p_i), handling 0*log(0) = 0 cleanly."""
    # TODO 1: mask p > 0, compute -sum(p * log(p)) / log(base)
    raise NotImplementedError


def cross_entropy(p, q, base=2.0):
    """Cross-entropy H(P, Q) = -sum_{p_i > 0} p_i * log_base(q_i).
    Returns float('inf') if any p_i > 0 has q_i <= 0.
    """
    # TODO 2: check support mismatch (p > 0 and q <= 0 -> inf), then compute -sum(p * log(q)) / log(base)
    raise NotImplementedError


def kl_divergence(p, q, base=2.0):
    """KL divergence D_KL(P || Q) = sum_{p_i > 0} p_i * log_base(p_i / q_i).
    Returns float('inf') if any p_i > 0 has q_i <= 0.
    """
    # TODO 3: handle support mismatch -> inf, then compute sum(p * log(p / q)) / log(base)
    raise NotImplementedError


def js_divergence(p, q, base=2.0):
    """Jensen-Shannon divergence: 0.5 * KL(P || M) + 0.5 * KL(Q || M), where M = 0.5 * (P + Q)."""
    # TODO 4: form midpoint M and average KL(P || M) and KL(Q || M)
    raise NotImplementedError


def mutual_information(joint, base=2.0):
    """Mutual information I(X; Y) = KL(P(X, Y) || P(X) * P(Y)) from a 2-D joint probability table."""
    # TODO 5: compute row and column marginals, outer product, and KL divergence
    raise NotImplementedError
