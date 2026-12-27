import math
import numpy as np


def _eval_kernel(u, kernel):
    """Evaluate normalized kernel K(u) integrating to 1 over (-inf, inf)."""
    if kernel == "gaussian":
        return np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
    if kernel == "epanechnikov":
        return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u * u), 0.0)
    if kernel == "uniform":
        return np.where(np.abs(u) <= 1.0, 0.5, 0.0)
    raise ValueError(f"Unknown kernel: {kernel}")


def kde_eval(grid, samples, bandwidth, kernel="gaussian"):
    """Evaluate 1-D kernel density estimate on `grid` given `samples` and `bandwidth` (> 0).
    Supports kernel in {'gaussian', 'epanechnikov', 'uniform'}. Returns 1-D float64 array.
    """
    g = np.asarray(grid, dtype=np.float64)
    x = np.asarray(samples, dtype=np.float64)
    h = float(bandwidth)
    if h <= 0.0:
        raise ValueError("bandwidth must be positive")
    u = (g[:, None] - x[None, :]) / h
    K = _eval_kernel(u, kernel)
    return np.mean(K, axis=1) / h


def silverman_bandwidth(samples):
    """Silverman's rule-of-thumb bandwidth: 0.9 * min(std, IQR / 1.34) * n^(-1/5)."""
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    std = float(np.std(x, ddof=1))
    q75, q25 = np.percentile(x, [75.0, 25.0])
    iqr = float(q75 - q25)
    scale = min(std, iqr / 1.34) if iqr > 0.0 else std
    return float(0.9 * scale * (n ** (-0.2)))


def cv_bandwidth(samples, candidates, kernel="gaussian"):
    """Leave-One-Out Cross-Validation log-likelihood bandwidth selector.
    Maximizes mean_i log p_{-i}(x_i) without self-inclusion.
    Returns (best_bandwidth, scores_array).
    """
    x = np.asarray(samples, dtype=np.float64)
    cands = np.asarray(candidates, dtype=np.float64)
    n = len(x)
    diff = x[:, None] - x[None, :]
    scores = np.empty(len(cands), dtype=np.float64)
    for idx, h in enumerate(cands):
        K = _eval_kernel(diff / h, kernel)
        np.fill_diagonal(K, 0.0)
        p_loo = np.sum(K, axis=1) / ((n - 1) * h)
        scores[idx] = float(np.mean(np.log(np.maximum(p_loo, 1e-300))))
    best_h = float(cands[int(np.argmax(scores))])
    return best_h, scores
