import math
import numpy as np
from stat_lab.math_utils import beta_ppf, log_beta, log_gamma


def beta_binomial_update(alpha, beta, successes, trials):
    """Conjugate Beta(alpha, beta) update after observing `successes` in `trials`.

    Returns (alpha_post, beta_post, post_mean, ci95) where ci95 = (lo, hi) is the
    equal-tailed 95% credible interval computed via beta_ppf.
    """
    # TODO 1: update alpha and beta, compute posterior mean and 95% credible interval
    raise NotImplementedError


def gamma_poisson_update(shape, rate, counts):
    """Conjugate Gamma(shape, rate) update for Poisson observations `counts`.

    Uses the shape-rate parameterization (mean = shape / rate).
    Returns (shape_post, rate_post, post_mean).
    """
    # TODO 2: update shape and rate with sufficient statistics of `counts`
    raise NotImplementedError


def normal_normal_update(mu0, var0, x, obs_var):
    """Conjugate Normal(mu0, var0) update for Gaussian data `x` with known variance `obs_var`.

    Returns (mu_post, var_post) via precision weighting.
    """
    # TODO 3: combine prior precision (1 / var0) and data precision (n / obs_var)
    raise NotImplementedError


def beta_binomial_predictive(alpha_post, beta_post, n_new, k_new):
    """Posterior predictive probability P(K_new = k_new | alpha_post, beta_post, n_new).

    Integrates Binomial(k_new | n_new, theta) against Beta(theta | alpha_post, beta_post)
    in log space using log_gamma and log_beta.
    """
    # TODO 4: compute log C(n_new, k_new) + log B(a+k, b+n-k) - log B(a, b) and exponentiate
    raise NotImplementedError
