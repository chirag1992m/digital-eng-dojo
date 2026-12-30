import math
import numpy as np
from stat_lab.math_utils import norm_ppf, norm_sf, rankdata, t_two_sided_p


def welch_ttest(a, b):
    """Welch's two-sample t-test (unequal variances). Returns (t_stat, df, p_value)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    sa2, sb2 = va / na, vb / nb
    se2 = sa2 + sb2
    if se2 <= 0.0:
        t_stat = 0.0 if ma == mb else math.copysign(math.inf, ma - mb)
        return t_stat, float(na + nb - 2), 1.0 if ma == mb else 0.0
    t_stat = (ma - mb) / math.sqrt(se2)
    df = (se2 ** 2) / ((sa2 ** 2) / (na - 1) + (sb2 ** 2) / (nb - 1))
    p_value = float(t_two_sided_p(t_stat, df))
    return float(t_stat), float(df), p_value


def permutation_test(a, b, n_perm=1000, seed=0):
    """Two-sided Monte Carlo permutation test on abs(mean(a) - mean(b)) with Phipson-Smyth correction."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    obs = abs(float(np.mean(a) - np.mean(b)))
    pooled = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diff = abs(float(np.mean(perm[:na]) - np.mean(perm[na:])))
        if diff >= obs - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def mann_whitney_u(a, b):
    """Two-sided Mann-Whitney U test using average ranks and tie-corrected normal approximation."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    n_tot = na + nb
    pooled = np.concatenate([a, b])
    ranks = rankdata(pooled)
    r_a = float(np.sum(ranks[:na]))
    u_a = r_a - na * (na + 1) / 2.0
    mu_u = na * nb / 2.0
    _, counts = np.unique(pooled, return_counts=True)
    c = counts.astype(np.float64)
    tie_term = float(np.sum(c ** 3 - c))
    var_u = (na * nb / 12.0) * ((n_tot + 1.0) - tie_term / (n_tot * (n_tot - 1.0)))
    if var_u <= 0.0:
        return float(u_a), 1.0
    z = abs(u_a - mu_u) / math.sqrt(var_u)
    p_value = float(2.0 * norm_sf(z))
    return float(u_a), p_value


def required_sample_size(mde, sigma, alpha=0.05, power=0.8):
    """Per-arm sample size for a two-sided two-sample z-test."""
    z_alpha = norm_ppf(1.0 - alpha / 2.0)
    z_beta = norm_ppf(power)
    n_per_arm = 2.0 * ((z_alpha + z_beta) * sigma / mde) ** 2
    return int(math.ceil(n_per_arm))
