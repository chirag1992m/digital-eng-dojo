import math
import numpy as np


def bootstrap_samples(x, stat_fn, n_boot=1000, seed=0):
    """Draw n_boot resamples WITH replacement of exact size len(x) and apply stat_fn to each.
    Returns 1-D float64 numpy array of length n_boot.
    """
    # TODO 1: resample with replacement of size len(x) using np.random.default_rng(seed)
    raise NotImplementedError


def percentile_ci(boot_stats, alpha=0.05):
    """Percentile bootstrap (1 - alpha) confidence interval: (q_{alpha/2}, q_{1 - alpha/2})."""
    # TODO 2: return (lo, hi) floats from quantiles of boot_stats
    raise NotImplementedError


def basic_ci(theta_hat, boot_stats, alpha=0.05):
    """Basic (pivotal) bootstrap CI: (2 * theta_hat - q_{1 - alpha/2}, 2 * theta_hat - q_{alpha/2})."""
    # TODO 3: reflect boot_stats quantiles around theta_hat
    raise NotImplementedError


def studentized_ci(x, stat_fn, n_boot=400, n_inner=40, alpha=0.05, seed=0):
    """Studentized (bootstrap-t) CI using nested inner bootstrap to estimate SE of each outer replicate.
    Returns (lo, hi) floats.
    """
    # TODO 4: for each outer resample x*, compute theta* = stat_fn(x*) and inner SE* from n_inner resamples of x*,
    #         form t* = (theta* - theta_hat) / SE*, and invert using outer SE = std(theta*, ddof=1).
    raise NotImplementedError


def jackknife_bias_se(x, stat_fn):
    """Leave-one-out jackknife bias, bias-corrected estimate, and standard error.
    Returns dict with keys: 'estimate', 'bias', 'corrected', 'se'.
    """
    # TODO 5: compute leave-one-out estimates, bias = (n - 1) * (mean_loo - estimate),
    #         corrected = estimate - bias, and jackknife SE.
    raise NotImplementedError
