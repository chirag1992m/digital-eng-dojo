import math
import numpy as np


def gaussian_elbo_exact(mu_q, log_sd_q, target_mean, target_prec):
    """Exact analytical ELBO = E_q[log p(z)] + H(q) for factorized Gaussian q = prod N(mu_i, sd_i^2)
    approximating normalized multivariate Normal p(z) = N(target_mean, target_prec^{-1}).

    Returns a scalar float (equals -KL(q || p) <= 0).
    """
    # TODO 1: compute exact analytical ELBO using logdet(target_prec), quadratic term, trace term, and entropy
    raise NotImplementedError


def mc_elbo_and_grad(mu_q, log_sd_q, log_p_fn, grad_log_p_fn, eps_samples):
    """Unbiased Monte Carlo ELBO and pathwise gradients via the reparameterization trick.

    Args:
        mu_q: shape (d,) variational mean
        log_sd_q: shape (d,) variational log standard deviations
        log_p_fn: callable z (d,) -> float log target density
        grad_log_p_fn: callable z (d,) -> ndarray (d,) gradient of log target density
        eps_samples: shape (S, d) standard normal noise samples

    Returns:
        (elbo, grad_mu, grad_log_sd)
    """
    # TODO 2: transform z = mu_q + exp(log_sd_q) * eps and compute ELBO and pathwise gradients
    raise NotImplementedError


def fit_mean_field_vi(log_p_fn, grad_log_p_fn, d, steps=200, lr=0.05, n_mc=32, seed=0):
    """Maximize ELBO for a d-dimensional mean-field Gaussian using reparameterized gradients.

    Returns (mu_q, sd_q, elbo_history) where mu_q and sd_q have shape (d,) and
    elbo_history is a 1D ndarray of length `steps`.
    """
    # TODO 3: optimize mu_q and log_sd_q by stochastic gradient ascent (e.g. Adam)
    raise NotImplementedError
