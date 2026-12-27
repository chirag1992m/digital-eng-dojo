import math
import numpy as np
from stat_lab.math_utils import norm_ppf, norm_sf


def fixed_horizon_z(diff, se):
    """Standard two-sided normal z-test. Returns (z_stat, p_value)."""
    diff = float(diff)
    se = float(se)
    if se <= 0.0:
        z = 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
        return z, 1.0 if diff == 0.0 else 0.0
    z = diff / se
    p = float(2.0 * norm_sf(abs(z)))
    return float(z), p


def obrien_fleming_boundary(alpha, num_looks):
    """Two-sided O'Brien-Fleming z-boundaries via Lan-DeMets alpha spending."""
    z_alpha = float(norm_ppf(1.0 - alpha / 2.0))
    t = np.arange(1, num_looks + 1, dtype=np.float64) / float(num_looks)
    spent = np.array([2.0 * norm_sf(z_alpha / math.sqrt(ti)) for ti in t], dtype=np.float64)
    inc = np.diff(np.concatenate([[0.0], spent]))
    bounds = np.array([
        -float(norm_ppf(d / 2.0)) if d > 1e-300 else z_alpha / math.sqrt(ti)
        for d, ti in zip(inc, t)
    ], dtype=np.float64)
    return bounds


def msprt_pvalue(sum_diff, n, sigma2, tau2=0.04):
    """Always-valid normal mixture SPRT p-value(s): 1 / max(1, max_{t <= k} Lambda_t)."""
    sd = np.asarray(sum_diff, dtype=np.float64)
    nn = np.asarray(n, dtype=np.float64)
    denom = sigma2 + nn * tau2
    log_lam = 0.5 * np.log(sigma2 / denom) + (tau2 * (sd ** 2)) / (2.0 * sigma2 * denom)
    if log_lam.ndim == 0:
        return float(math.exp(-max(0.0, float(log_lam))))
    running_max = np.maximum.accumulate(np.maximum(0.0, log_lam))
    return np.exp(-running_max)
