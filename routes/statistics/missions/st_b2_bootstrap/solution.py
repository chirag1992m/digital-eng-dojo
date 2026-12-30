import math
import numpy as np


def bootstrap_samples(x, stat_fn, n_boot=1000, seed=0):
    """Draw n_boot resamples WITH replacement of exact size len(x) and apply stat_fn to each.
    Returns 1-D float64 numpy array of length n_boot.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = arr[idx]
    out = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        out[b] = float(stat_fn(samples[b]))
    return out


def percentile_ci(boot_stats, alpha=0.05):
    """Percentile bootstrap (1 - alpha) confidence interval: (q_{alpha/2}, q_{1 - alpha/2})."""
    lo, hi = np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def basic_ci(theta_hat, boot_stats, alpha=0.05):
    """Basic (pivotal) bootstrap CI: (2 * theta_hat - q_{1 - alpha/2}, 2 * theta_hat - q_{alpha/2})."""
    q_lo, q_hi = np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(2.0 * theta_hat - q_hi), float(2.0 * theta_hat - q_lo))


def studentized_ci(x, stat_fn, n_boot=400, n_inner=40, alpha=0.05, seed=0):
    """Studentized (bootstrap-t) CI using nested inner bootstrap to estimate SE of each outer replicate.
    Returns (lo, hi) floats.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    theta_hat = float(stat_fn(arr))
    outer_samples = arr[rng.integers(0, n, size=(n_boot, n))]
    inner_idx = rng.integers(0, n, size=(n_boot, n_inner, n))
    boot_stats = np.empty(n_boot, dtype=np.float64)
    t_list = []
    for b in range(n_boot):
        xb = outer_samples[b]
        tb = float(stat_fn(xb))
        boot_stats[b] = tb
        inner_samples = xb[inner_idx[b]]
        inner_vals = np.empty(n_inner, dtype=np.float64)
        for m in range(n_inner):
            inner_vals[m] = float(stat_fn(inner_samples[m]))
        se_b = float(np.std(inner_vals, ddof=1))
        if se_b > 1e-12:
            t_list.append((tb - theta_hat) / se_b)
    se_hat = float(np.std(boot_stats, ddof=1))
    if not t_list:
        return (theta_hat, theta_hat)
    t_lo, t_hi = np.quantile(t_list, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(theta_hat - t_hi * se_hat), float(theta_hat - t_lo * se_hat))


def jackknife_bias_se(x, stat_fn):
    """Leave-one-out jackknife bias, bias-corrected estimate, and standard error.
    Returns dict with keys: 'estimate', 'bias', 'corrected', 'se'.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    theta_hat = float(stat_fn(arr))
    loo = np.empty(n, dtype=np.float64)
    for i in range(n):
        loo[i] = float(stat_fn(np.delete(arr, i)))
    mean_loo = float(np.mean(loo))
    bias = (n - 1.0) * (mean_loo - theta_hat)
    se = math.sqrt(((n - 1.0) / n) * float(np.sum((loo - mean_loo) ** 2)))
    return {
        "estimate": theta_hat,
        "bias": float(bias),
        "corrected": float(theta_hat - bias),
        "se": float(se),
    }
