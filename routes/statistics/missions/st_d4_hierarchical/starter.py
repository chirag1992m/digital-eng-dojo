import math
import numpy as np
from stat_lab.math_utils import logsumexp


def complete_pooling(y, sigma):
    """Precision-weighted complete pooling (tau = 0: all groups share common mean mu).

    Returns (mu_hat, se_mu).
    """
    # TODO 1: precision-weighted mean and standard error using weights 1 / sigma^2
    raise NotImplementedError


def partial_pooling_given_tau(y, sigma, tau):
    """Exact hierarchical Normal posterior conditional on between-group SD `tau`.

    Model: y_j | theta_j ~ N(theta_j, sigma_j^2), theta_j | mu, tau ~ N(mu, tau^2),
    with flat hyperprior p(mu | tau) propto 1.

    Returns (mu_hat, v_mu, theta_means, theta_sds) where theta_means and theta_sds
    are 1D ndarrays of shape (J,) marginalized over mu | y, tau.
    """
    # TODO 2: compute mu_hat(tau), V_mu(tau), and school-level posterior means & SDs
    raise NotImplementedError


def marginal_log_prob_tau(y, sigma, tau):
    """Exact marginal log-likelihood log p(y | tau) integrating out mu and theta (BDA3 Eq. 5.21).

    Returns:
        0.5 * log(V_mu) - 0.5 * sum(log(sigma^2 + tau^2))
        - 0.5 * sum((y - mu_hat)^2 / (sigma^2 + tau^2))
    """
    # TODO 3: compute exact BDA3 Eq. 5.21 marginal log-likelihood for given tau
    raise NotImplementedError


def hierarchical_eight_schools(y, sigma, tau_grid, prior_scale=None):
    """Grid integration over `tau_grid` (flat prior if prior_scale is None, else half-Cauchy).

    Returns (w_tau, mu_post, theta_post, theta_sd):
        w_tau: normalized posterior probabilities over tau_grid (sums to 1)
        mu_post: posterior mean of global mean mu (float)
        theta_post: posterior mean of each group effect theta_j (shape (J,))
        theta_sd: posterior SD of each group effect theta_j (shape (J,))
    """
    # TODO 4: evaluate marginal_log_prob_tau on tau_grid, normalize weights, marginalize mu & theta
    raise NotImplementedError
