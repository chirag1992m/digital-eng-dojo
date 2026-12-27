import math
import numpy as np
from cml_lab.utils import pairwise_sq_dists


def rbf_kernel(X1, X2, lengthscale=1.0, variance=1.0):
    """Covariance variance * exp(-||a - b||^2 / (2 * lengthscale^2)) between every pair of rows.
    X1: (n, d), X2: (m, d). Returns (n, m).
    """
    return variance * np.exp(-0.5 * pairwise_sq_dists(X1, X2) / lengthscale**2)


def gp_posterior(X_tr, y_tr, X_te, lengthscale=1.0, variance=1.0, noise_var=0.05):
    """Posterior mean and variance of the smooth function at X_te, given noisy observations.

    The prior mean is zero, so standardize y_tr first. Factor K + (noise_var + 1e-8) * I with Cholesky.
    Returns (mu, var), both of shape (m,). var excludes observation noise and is never negative.
    """
    K = rbf_kernel(X_tr, X_tr, lengthscale, variance)
    K_s = rbf_kernel(X_tr, X_te, lengthscale, variance)
    L = np.linalg.cholesky(K + (noise_var + 1e-8) * np.eye(len(X_tr)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr))
    mu = K_s.T @ alpha
    v = np.linalg.solve(L, K_s)
    var = variance - np.sum(v * v, axis=0)
    return mu, np.maximum(var, 0.0)


def gp_log_marginal_likelihood(X_tr, y_tr, lengthscale=1.0, variance=1.0, noise_var=0.05):
    """Log-probability of the observations under the GP prior: data fit, complexity penalty, constant.
    Returns a float. Uses the same jittered Cholesky factor as gp_posterior.
    """
    n = len(X_tr)
    K = rbf_kernel(X_tr, X_tr, lengthscale, variance)
    L = np.linalg.cholesky(K + (noise_var + 1e-8) * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr))
    data_fit = -0.5 * float(np.dot(y_tr, alpha))
    complexity = -float(np.sum(np.log(np.diag(L))))
    return data_fit + complexity - 0.5 * n * math.log(2.0 * math.pi)
