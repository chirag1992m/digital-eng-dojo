import math
import numpy as np
from stat_lab.math_utils import norm_ppf, norm_sf


def fixed_horizon_z(diff, se):
    """Standard two-sided normal z-test.

    Returns (z_stat, p_value) where z_stat = diff / se and p_value = 2 * norm_sf(abs(z_stat)).
    """
    # TODO 1: compute z = diff / se and two-sided normal p-value
    raise NotImplementedError


def obrien_fleming_boundary(alpha, num_looks):
    """Two-sided O'Brien-Fleming group-sequential z-boundaries via Lan-DeMets alpha spending.

    At information fractions t_k = k / num_looks (k = 1..num_looks):
      alpha_cum(t_k) = 2 * norm_sf(z_{1 - alpha/2} / sqrt(t_k))
      delta_k = alpha_cum(t_k) - alpha_cum(t_{k-1})
      z_k = -norm_ppf(delta_k / 2)
    Returns 1D float64 numpy array of length num_looks.
    """
    # TODO 2: compute cumulative alpha spent at each look, incremental delta_k, and z-boundaries
    raise NotImplementedError


def msprt_pvalue(sum_diff, n, sigma2, tau2=0.04):
    """Always-valid normal mixture SPRT p-value(s): min(1, 1 / max_{t <= k} Lambda_t).

    Closed-form normal mixture Bayes factor (with sum_diff = n * mean_diff):
      Lambda_t = sqrt(sigma2 / (sigma2 + n_t * tau2))
                 * exp(tau2 * sum_diff_t^2 / (2 * sigma2 * (sigma2 + n_t * tau2)))

    If sum_diff and n are scalars, returns float min(1, 1 / Lambda).
    If sum_diff and n are 1D trajectories over looks, returns 1D float64 array of
    monotonically non-increasing always-valid p-values.
    """
    # TODO 3: compute log_lam safely, apply running maximum over looks, and return exp(-running_max)
    raise NotImplementedError
