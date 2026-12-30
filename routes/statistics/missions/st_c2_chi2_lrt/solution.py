import numpy as np
from stat_lab.math_utils import chi2_sf


def chi2_gof(observed, expected):
    """Pearson's chi-square goodness-of-fit test. Returns (stat, df, p_value)."""
    obs = np.asarray(observed, dtype=np.float64)
    exp = np.asarray(expected, dtype=np.float64)
    stat = float(np.sum(((obs - exp) ** 2) / exp))
    df = int(len(obs) - 1)
    p_value = float(chi2_sf(stat, df))
    return stat, df, p_value


def g_test_gof(observed, expected):
    """Wilks's likelihood-ratio G-test for goodness of fit. Returns (stat, df, p_value)."""
    obs = np.asarray(observed, dtype=np.float64)
    exp = np.asarray(expected, dtype=np.float64)
    mask = obs > 0
    stat = float(2.0 * np.sum(obs[mask] * np.log(obs[mask] / exp[mask])))
    df = int(len(obs) - 1)
    p_value = float(chi2_sf(stat, df))
    return stat, df, p_value


def chi2_independence(table):
    """Pearson's chi-square test of independence on a 2D contingency table. Returns (stat, df, p_value)."""
    obs = np.asarray(table, dtype=np.float64)
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    total = float(obs.sum())
    exp = (row_sums @ col_sums) / total
    stat = float(np.sum(((obs - exp) ** 2) / exp))
    df = int((obs.shape[0] - 1) * (obs.shape[1] - 1))
    p_value = float(chi2_sf(stat, df))
    return stat, df, p_value


def check_srm(counts, target_ratios, alpha=0.001):
    """Check an experiment traffic split for Sample Ratio Mismatch. Returns (is_srm, p_value, chi2_stat)."""
    obs = np.asarray(counts, dtype=np.float64)
    ratios = np.asarray(target_ratios, dtype=np.float64)
    ratios = ratios / np.sum(ratios)
    expected = float(np.sum(obs)) * ratios
    stat, _, p_value = chi2_gof(obs, expected)
    is_srm = bool(p_value < alpha)
    return is_srm, float(p_value), float(stat)
