import math
import numpy as np
from stat_lab.math_utils import logsumexp


def e_step(X, weights, means, covs):
    """E-step of a full-covariance Gaussian Mixture Model.
    X: (n, d), weights: (K,), means: (K, d), covs: (K, d, d).
    Returns (gamma, total_log_lik) where gamma has shape (n, K) and rows sum to 1.
    """
    # TODO 1: compute exact multi-D Gaussian log-densities + log(weights),
    #         normalize with logsumexp to get responsibilities gamma and total log-likelihood.
    raise NotImplementedError


def m_step(X, gamma, reg=1e-5):
    """M-step updating mixture weights, means, and regularized full covariances.
    X: (n, d), gamma: (n, K).
    Returns (weights, means, covs).
    """
    # TODO 2: compute effective counts nk = sum(gamma, axis=0), updated weights, means,
    #         and weighted covariances with reg * I_d added for numerical stability.
    raise NotImplementedError


def fit_gmm(X, K, max_iter=80, tol=1e-5, seed=0):
    """Fit a K-component full-covariance GMM via EM.
    Returns dict with keys: 'weights', 'means', 'covs', 'gamma', 'log_lik', 'history'.
    """
    # TODO 3: initialize weights, means (e.g. k-means++ using np.random.default_rng(seed)), and covs,
    #         then alternate e_step and m_step while tracking monotonic log-likelihood history until tol.
    raise NotImplementedError


def gmm_bic(log_lik, n, K, d):
    """Bayesian Information Criterion for a K-component d-dimensional full-covariance GMM.
    BIC = -2 * log_lik + num_params * log(n).
    """
    # TODO 4: count free parameters (K - 1 weights + K*d means + K*d*(d+1)//2 cov entries) and return BIC.
    raise NotImplementedError
