import numpy as np


def bonferroni(pvals, alpha=0.05):
    """Bonferroni FWER adjustment. Returns (reject, adj_pvals) in original order."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=bool), np.array([], dtype=np.float64)
    adj = np.minimum(1.0, p * m)
    reject = adj <= alpha
    return reject, adj


def holm_bonferroni(pvals, alpha=0.05):
    """Holm-Bonferroni step-down FWER control. Returns (reject, adj_pvals) in original order."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=bool), np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    raw = p_sorted * (m - np.arange(m, dtype=np.float64))
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(raw))
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    reject = adj <= alpha
    return reject, adj


def benjamini_hochberg(pvals, q=0.05):
    """Benjamini-Hochberg step-up FDR control. Returns (reject, qvals) in original order."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=bool), np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw = p_sorted * (m / ranks)
    q_sorted = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    qvals = np.empty(m, dtype=np.float64)
    qvals[order] = q_sorted
    reject = qvals <= q
    return reject, qvals
