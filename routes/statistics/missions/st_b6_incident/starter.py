"""A resampling & CI pipeline shipped to production. Nothing crashes, yet 95% CIs cover only ~61%.
There are three silent bugs in this file."""
import math
import numpy as np
from stat_lab.math_utils import t_ppf  # available for Student-t quantiles


def cluster_bootstrap_ci(values, cluster_ids, n_boot=300, alpha=0.05, seed=0):
    """(1 - alpha) bootstrap confidence interval for the mean of clustered observations.
    Observations sharing a cluster_id (e.g., repeated sessions from the same user) are correlated.
    """
    vals = np.asarray(values, dtype=np.float64)
    n = len(vals)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(vals[idx], axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def bootstrap_mean_se(x, n_boot=500, seed=0):
    """Bootstrap standard error of the sample mean."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = rng.choice(arr, size=n, replace=False)
        boot_means[b] = float(np.mean(sample))
    return float(np.std(boot_means, ddof=1))


def small_sample_ci(x, alpha=0.05):
    """Exact (1 - alpha) confidence interval for the mean of a small normal sample."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=0)) / math.sqrt(n)
    half = 1.96 * se
    return (mean - half, mean + half)
