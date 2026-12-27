import math
import numpy as np
from cml_lab.utils import pairwise_sq_dists


def rbf_kernel(X1, X2, lengthscale=1.0, variance=1.0):
    """Covariance variance * exp(-||a - b||^2 / (2 * lengthscale^2)) between every pair of rows.
    X1: (n, d), X2: (m, d). Returns (n, m).
    """
    # TODO 1: variance * exp(-squared distance / (2 * lengthscale^2)) for every pair of rows
    raise NotImplementedError


def gp_posterior(X_tr, y_tr, X_te, lengthscale=1.0, variance=1.0, noise_var=0.05):
    """Posterior mean and variance of the smooth function at X_te, given noisy observations.

    The prior mean is zero, so standardize y_tr first. Factor K + (noise_var + 1e-8) * I with Cholesky.
    Returns (mu, var), both of shape (m,). var excludes observation noise and is never negative.
    """
    # TODO 2: Cholesky-factor the noisy training kernel, solve for alpha and v,
    #         then mean = K_s.T @ alpha and var = variance - column sums of v * v, clipped at 0
    raise NotImplementedError


def gp_log_marginal_likelihood(X_tr, y_tr, lengthscale=1.0, variance=1.0, noise_var=0.05):
    """Log-probability of the observations under the GP prior: data fit, complexity penalty, constant.
    Returns a float. Uses the same jittered Cholesky factor as gp_posterior.
    """
    # TODO 3: -0.5 * y @ alpha - sum(log(diag(L))) - 0.5 * n * log(2 * pi)
    raise NotImplementedError
