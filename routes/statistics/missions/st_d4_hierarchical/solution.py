import math
import numpy as np
from stat_lab.math_utils import logsumexp


def complete_pooling(y, sigma):
    """Precision-weighted complete pooling (tau = 0: all groups share common mean mu).

    Returns (mu_hat, se_mu).
    """
    y = np.asarray(y, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    prec = 1.0 / (sigma * sigma)
    total_prec = float(np.sum(prec))
    mu_hat = float(np.sum(prec * y) / total_prec)
    se_mu = float(1.0 / math.sqrt(total_prec))
    return mu_hat, se_mu


def partial_pooling_given_tau(y, sigma, tau):
    """Exact hierarchical Normal posterior conditional on between-group SD `tau`.

    Model: y_j | theta_j ~ N(theta_j, sigma_j^2), theta_j | mu, tau ~ N(mu, tau^2),
    with flat hyperprior p(mu | tau) propto 1.

    Returns (mu_hat, v_mu, theta_means, theta_sds) where theta_means and theta_sds
    are 1D ndarrays of shape (J,) marginalized over mu | y, tau.
    """
    y = np.asarray(y, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    s2 = sigma * sigma
    t2 = float(tau) * float(tau)
    v_tot = s2 + t2
    inv_v = 1.0 / v_tot
    v_mu = float(1.0 / np.sum(inv_v))
    mu_hat = float(v_mu * np.sum(y * inv_v))

    shrink = s2 / v_tot
    theta_means = (1.0 - shrink) * y + shrink * mu_hat
    cond_var = shrink * t2
    theta_vars = cond_var + (shrink * shrink) * v_mu
    theta_sds = np.sqrt(np.maximum(theta_vars, 0.0))
    return mu_hat, v_mu, theta_means, theta_sds


def marginal_log_prob_tau(y, sigma, tau):
    """Exact marginal log-likelihood log p(y | tau) integrating out mu and theta (BDA3 Eq. 5.21).

    Returns:
        0.5 * log(V_mu) - 0.5 * sum(log(sigma^2 + tau^2))
        - 0.5 * sum((y - mu_hat)^2 / (sigma^2 + tau^2))
    """
    y = np.asarray(y, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    v_tot = sigma * sigma + float(tau) * float(tau)
    inv_v = 1.0 / v_tot
    v_mu = float(1.0 / np.sum(inv_v))
    mu_hat = float(v_mu * np.sum(y * inv_v))
    quad = float(np.sum(((y - mu_hat) ** 2) * inv_v))
    return float(0.5 * math.log(v_mu) - 0.5 * float(np.sum(np.log(v_tot))) - 0.5 * quad)


def hierarchical_eight_schools(y, sigma, tau_grid, prior_scale=None):
    """Grid integration over `tau_grid` (flat prior if prior_scale is None, else half-Cauchy).

    Returns (w_tau, mu_post, theta_post, theta_sd):
        w_tau: normalized posterior probabilities over tau_grid (sums to 1)
        mu_post: posterior mean of global mean mu (float)
        theta_post: posterior mean of each group effect theta_j (shape (J,))
        theta_sd: posterior SD of each group effect theta_j (shape (J,))
    """
    y = np.asarray(y, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    taus = np.asarray(tau_grid, dtype=np.float64)

    log_p = np.array([marginal_log_prob_tau(y, sigma, t) for t in taus], dtype=np.float64)
    if prior_scale is not None:
        log_p = log_p - np.log1p((taus / float(prior_scale)) ** 2)
    w_tau = np.exp(log_p - logsumexp(log_p))

    mus = np.empty(taus.size, dtype=np.float64)
    thetas = np.empty((taus.size, y.size), dtype=np.float64)
    sds = np.empty((taus.size, y.size), dtype=np.float64)
    for i, t in enumerate(taus):
        mu_t, _, th_t, sd_t = partial_pooling_given_tau(y, sigma, t)
        mus[i] = mu_t
        thetas[i] = th_t
        sds[i] = sd_t

    mu_post = float(np.sum(w_tau * mus))
    theta_post = np.sum(w_tau[:, None] * thetas, axis=0)
    theta_var = np.sum(w_tau[:, None] * (sds * sds + (thetas - theta_post[None, :]) ** 2), axis=0)
    theta_sd = np.sqrt(np.maximum(theta_var, 0.0))
    return w_tau, mu_post, theta_post, theta_sd
