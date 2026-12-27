import numpy as np
from stat_lab.math_utils import chi2_sf


def chi2_gof(observed, expected):
    """Pearson's chi-square goodness-of-fit test.

    Returns (stat, df, p_value) with df = len(observed) - 1.
    """
    # TODO 1: compute sum((O - E)^2 / E), df, and chi2_sf(stat, df)
    raise NotImplementedError


def g_test_gof(observed, expected):
    """Wilks's likelihood-ratio G-test for goodness of fit.

    G = 2 * sum(O * log(O / E)) over bins with O > 0.
    Returns (stat, df, p_value) with df = len(observed) - 1.
    """
    # TODO 2: compute 2 * sum(O * log(O / E)) safely for O > 0, df, and chi2_sf(stat, df)
    raise NotImplementedError


def chi2_independence(table):
    """Pearson's chi-square test of independence on a 2D contingency table.

    Expected cell (i, j) = row_sum[i] * col_sum[j] / total, df = (R - 1) * (C - 1).
    Returns (stat, df, p_value).
    """
    # TODO 3: compute expected outer-product table, chi2 statistic, df, and p-value
    raise NotImplementedError


def check_srm(counts, target_ratios, alpha=0.001):
    """Check an A/B (or multi-arm) traffic split for Sample Ratio Mismatch.

    Normalizes target_ratios to sum to 1, runs chi2_gof against total * ratios,
    and flags is_srm = (p_value < alpha).
    Returns (is_srm, p_value, chi2_stat).
    """
    # TODO 4: normalize target_ratios, compute expected counts, run chi2_gof, return (is_srm, p_value, stat)
    raise NotImplementedError
