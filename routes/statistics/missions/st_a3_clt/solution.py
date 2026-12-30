import math
import numpy as np
from stat_lab.math_utils import norm_cdf


def clt_z_scores(samples_2d, mu, sigma):
    """Standardized sample means Z = sqrt(n) * (Xbar - mu) / sigma for each row of samples_2d.
    samples_2d: 2-D array of shape (num_trials, n).
    Returns a 1-D float64 NumPy array of shape (num_trials,).
    """
    arr = np.asarray(samples_2d, dtype=np.float64)
    n = arr.shape[1]
    means = np.mean(arr, axis=1)
    return (means - float(mu)) / (float(sigma) / math.sqrt(n))


def ks_distance_to_normal(z):
    """Exact one-sample Kolmogorov-Smirnov distance sup_t |F_m(t) - Phi(t)|
    between the empirical CDF of z and the standard normal CDF (stat_lab.math_utils.norm_cdf).
    """
    zs = np.sort(np.asarray(z, dtype=np.float64))
    m = len(zs)
    u = norm_cdf(zs)
    i = np.arange(1, m + 1, dtype=np.float64)
    d_plus = float(np.max(i / m - u))
    d_minus = float(np.max(u - (i - 1.0) / m))
    return max(d_plus, d_minus)


def hoeffding_bound(n, eps, a=0.0, b=1.0):
    """Two-sided Hoeffding upper bound on P(|Xbar_n - E[Xbar_n]| >= eps) for i.i.d. X_i in [a, b].
    Clamped to [0.0, 1.0]. Supports scalars (returning float) or NumPy arrays.
    """
    n_arr = np.asarray(n, dtype=np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    span = float(b - a)
    out = np.minimum(1.0, 2.0 * np.exp(-2.0 * n_arr * (eps_arr ** 2) / (span * span)))
    return float(out) if out.ndim == 0 else out


def chebyshev_bound(n, eps, var):
    """Two-sided Chebyshev upper bound on P(|Xbar_n - mu| >= eps) given single-sample variance `var`.
    Clamped to [0.0, 1.0]. Supports scalars (returning float) or NumPy arrays.
    """
    n_arr = np.asarray(n, dtype=np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    out = np.minimum(1.0, float(var) / (n_arr * (eps_arr ** 2)))
    return float(out) if out.ndim == 0 else out
