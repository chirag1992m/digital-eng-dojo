import math
import numpy as np


def entropy(p, base=2.0):
    """Shannon entropy H(P) = -sum_{p_i > 0} p_i * log_base(p_i), handling 0*log(0) = 0 cleanly."""
    arr = np.asarray(p, dtype=np.float64)
    mask = arr > 0.0
    if not np.any(mask):
        return 0.0
    val = float(-np.sum(arr[mask] * np.log(arr[mask])) / math.log(base))
    return 0.0 if abs(val) < 1e-15 else val


def cross_entropy(p, q, base=2.0):
    """Cross-entropy H(P, Q) = -sum_{p_i > 0} p_i * log_base(q_i).
    Returns float('inf') if any p_i > 0 has q_i <= 0.
    """
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    mask = pa > 0.0
    if np.any(qa[mask] <= 0.0):
        return float("inf")
    val = float(-np.sum(pa[mask] * np.log(qa[mask])) / math.log(base))
    return 0.0 if abs(val) < 1e-15 else val


def kl_divergence(p, q, base=2.0):
    """KL divergence D_KL(P || Q) = sum_{p_i > 0} p_i * log_base(p_i / q_i).
    Returns float('inf') if any p_i > 0 has q_i <= 0.
    """
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    mask = pa > 0.0
    if np.any(qa[mask] <= 0.0):
        return float("inf")
    val = float(np.sum(pa[mask] * (np.log(pa[mask]) - np.log(qa[mask]))) / math.log(base))
    return max(0.0, val)


def js_divergence(p, q, base=2.0):
    """Jensen-Shannon divergence: 0.5 * KL(P || M) + 0.5 * KL(Q || M), where M = 0.5 * (P + Q)."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    mid = 0.5 * (pa + qa)
    return 0.5 * kl_divergence(pa, mid, base=base) + 0.5 * kl_divergence(qa, mid, base=base)


def mutual_information(joint, base=2.0):
    """Mutual information I(X; Y) = KL(P(X, Y) || P(X) * P(Y)) from a 2-D joint probability table."""
    j = np.asarray(joint, dtype=np.float64)
    px = np.sum(j, axis=1)
    py = np.sum(j, axis=0)
    indep = np.outer(px, py)
    return kl_divergence(j.ravel(), indep.ravel(), base=base)
