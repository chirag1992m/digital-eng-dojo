import math
import numpy as np
from stat_lab.math_utils import norm_ppf, norm_sf, rankdata, t_two_sided_p


def welch_ttest(a, b):
    """Welch's two-sample t-test (unequal variances).

    Uses t = (mean(a) - mean(b)) / sqrt(s_a^2/n_a + s_b^2/n_b),
    Welch-Satterthwaite df, and t_two_sided_p(t, df).
    Returns (t_stat, df, p_value).
    """
    # TODO 1: compute means, unbiased variances (ddof=1), Welch t-stat, Welch-Satterthwaite df, and two-sided p-value
    raise NotImplementedError


def permutation_test(a, b, n_perm=1000, seed=0):
    """Two-sided Monte Carlo permutation test on abs(mean(a) - mean(b)).

    Uses np.random.default_rng(seed) and the Phipson-Smyth correction:
    (count + 1) / (n_perm + 1), where count is the number of permutations
    with |diff_perm| >= |diff_obs|.
    Returns float p_value.
    """
    # TODO 2: pool a and b, run n_perm random shuffles, and return (count + 1) / (n_perm + 1)
    raise NotImplementedError


def mann_whitney_u(a, b):
    """Two-sided Mann-Whitney U test using average ranks and tie-corrected normal approximation.

    U_a = sum(ranks[:n_a]) - n_a * (n_a + 1) / 2
    Var(U) = (n_a * n_b / 12) * ((N + 1) - sum(t^3 - t) / (N * (N - 1)))
    Returns (u_stat, p_value).
    """
    # TODO 3: rank pooled values with rankdata, compute U_a, tie-corrected variance, z-score, and two-sided p-value
    raise NotImplementedError


def required_sample_size(mde, sigma, alpha=0.05, power=0.8):
    """Per-arm sample size for a two-sided two-sample z-test.

    Returns int ceiling of 2 * ((z_{1-alpha/2} + z_{power}) * sigma / mde)^2.
    """
    # TODO 4: use norm_ppf to compute z_alpha and z_beta, then return math.ceil(...)
    raise NotImplementedError
