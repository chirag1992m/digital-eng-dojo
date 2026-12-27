import math
import numpy as np
from stat_lab.math_utils import t_ppf


def cluster_bootstrap_ci(values, cluster_ids, n_boot=300, alpha=0.05, seed=0):
    """(1 - alpha) bootstrap confidence interval for the mean of clustered observations.
    Resamples whole clusters with replacement so within-cluster correlation is preserved.
    """
    vals = np.asarray(values, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    _, inv = np.unique(cids, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    cluster_sums = np.bincount(inv, weights=vals, minlength=n_clusters).astype(np.float64)
    cluster_counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = np.sum(cluster_sums[idx], axis=1) / np.sum(cluster_counts[idx], axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def bootstrap_mean_se(x, n_boot=500, seed=0):
    """Bootstrap standard error of the sample mean (resampling WITH replacement of size len(x))."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    return float(np.std(boot_means, ddof=1))


def small_sample_ci(x, alpha=0.05):
    """Exact (1 - alpha) Student-t confidence interval for the mean of a small normal sample."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1)) / math.sqrt(n)
    crit = t_ppf(1.0 - alpha / 2.0, n - 1)
    half = crit * se
    return (float(mean - half), float(mean + half))
