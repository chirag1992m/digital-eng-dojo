import math
import numpy as np
from stat_lab.math_utils import beta_ppf, log_beta, log_gamma


def beta_binomial_update(alpha, beta, successes, trials):
    """Conjugate Beta(alpha, beta) update after observing `successes` in `trials`.

    Returns (alpha_post, beta_post, post_mean, ci95) where ci95 = (lo, hi) is the
    equal-tailed 95% credible interval computed via beta_ppf.
    """
    alpha_post = float(alpha + successes)
    beta_post = float(beta + (trials - successes))
    post_mean = alpha_post / (alpha_post + beta_post)
    lo = float(beta_ppf(0.025, alpha_post, beta_post))
    hi = float(beta_ppf(0.975, alpha_post, beta_post))
    return alpha_post, beta_post, post_mean, (lo, hi)


def gamma_poisson_update(shape, rate, counts):
    """Conjugate Gamma(shape, rate) update for Poisson observations `counts`.

    Uses the shape-rate parameterization (mean = shape / rate).
    Returns (shape_post, rate_post, post_mean).
    """
    arr = np.asarray(counts, dtype=np.float64)
    shape_post = float(shape + np.sum(arr))
    rate_post = float(rate + arr.size)
    post_mean = shape_post / rate_post
    return shape_post, rate_post, post_mean


def normal_normal_update(mu0, var0, x, obs_var):
    """Conjugate Normal(mu0, var0) update for Gaussian data `x` with known variance `obs_var`.

    Returns (mu_post, var_post) via precision weighting.
    """
    arr = np.asarray(x, dtype=np.float64)
    prec0 = 1.0 / float(var0)
    prec_data = arr.size / float(obs_var)
    prec_post = prec0 + prec_data
    var_post = 1.0 / prec_post
    mu_post = var_post * (prec0 * float(mu0) + float(np.sum(arr)) / float(obs_var))
    return float(mu_post), float(var_post)


def beta_binomial_predictive(alpha_post, beta_post, n_new, k_new):
    """Posterior predictive probability P(K_new = k_new | alpha_post, beta_post, n_new).

    Integrates Binomial(k_new | n_new, theta) against Beta(theta | alpha_post, beta_post)
    in log space using log_gamma and log_beta.
    """
    if k_new < 0 or k_new > n_new:
        return 0.0
    log_comb = log_gamma(n_new + 1) - log_gamma(k_new + 1) - log_gamma(n_new - k_new + 1)
    log_ratio = log_beta(alpha_post + k_new, beta_post + n_new - k_new) - log_beta(alpha_post, beta_post)
    return float(math.exp(log_comb + log_ratio))
