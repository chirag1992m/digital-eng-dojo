import math
import numpy as np
from stat_lab.math_utils import norm_cdf


def clt_z_scores(samples_2d, mu, sigma):
    """Standardized sample means Z = sqrt(n) * (Xbar - mu) / sigma for each row of samples_2d.
    samples_2d: 2-D array of shape (num_trials, n).
    Returns a 1-D float64 NumPy array of shape (num_trials,).
    """
    # TODO 1: compute row means and standardize by sigma / sqrt(n)
    raise NotImplementedError


def ks_distance_to_normal(z):
    """Exact one-sample Kolmogorov-Smirnov distance sup_t |F_m(t) - Phi(t)|
    between the empirical CDF of z and the standard normal CDF (stat_lab.math_utils.norm_cdf).
    """
    # TODO 2: sort z, evaluate norm_cdf, and take max over both jump sides (i/m - u_i and u_i - (i-1)/m)
    raise NotImplementedError


def hoeffding_bound(n, eps, a=0.0, b=1.0):
    """Two-sided Hoeffding upper bound on P(|Xbar_n - E[Xbar_n]| >= eps) for i.i.d. X_i in [a, b].
    Clamped to [0.0, 1.0]. Supports scalars (returning float) or NumPy arrays.
    """
    # TODO 3: return min(1.0, 2 * exp(-2 * n * eps^2 / (b - a)^2))
    raise NotImplementedError


def chebyshev_bound(n, eps, var):
    """Two-sided Chebyshev upper bound on P(|Xbar_n - mu| >= eps) given single-sample variance `var`.
    Clamped to [0.0, 1.0]. Supports scalars (returning float) or NumPy arrays.
    """
    # TODO 4: return min(1.0, var / (n * eps^2))
    raise NotImplementedError
