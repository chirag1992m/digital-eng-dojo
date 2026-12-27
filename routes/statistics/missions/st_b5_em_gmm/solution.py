import math
import numpy as np
from stat_lab.math_utils import logsumexp


def e_step(X, weights, means, covs):
    """E-step of a full-covariance Gaussian Mixture Model.
    X: (n, d), weights: (K,), means: (K, d), covs: (K, d, d).
    Returns (gamma, total_log_lik) where gamma has shape (n, K) and rows sum to 1.
    """
    arr = np.asarray(X, dtype=np.float64)
    n, d = arr.shape
    K = len(weights)
    log_prob = np.empty((n, K), dtype=np.float64)
    const = d * math.log(2.0 * math.pi)
    for k in range(K):
        diff = arr - means[k]
        cov_k = covs[k]
        sign, logdet = np.linalg.slogdet(cov_k)
        if sign <= 0.0:
            cov_k = cov_k + 1e-6 * np.eye(d)
            _, logdet = np.linalg.slogdet(cov_k)
        solved = np.linalg.solve(cov_k, diff.T).T
        maha = np.sum(diff * solved, axis=1)
        log_prob[:, k] = math.log(max(float(weights[k]), 1e-300)) - 0.5 * (const + logdet + maha)
    log_norm = logsumexp(log_prob, axis=1, keepdims=True)
    gamma = np.exp(log_prob - log_norm)
    return gamma, float(np.sum(log_norm))


def m_step(X, gamma, reg=1e-5):
    """M-step updating mixture weights, means, and regularized full covariances.
    X: (n, d), gamma: (n, K).
    Returns (weights, means, covs).
    """
    arr = np.asarray(X, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    n, d = arr.shape
    K = g.shape[1]
    nk = np.sum(g, axis=0)
    nk_safe = np.maximum(nk, 1e-12)
    weights = nk / float(n)
    means = (g.T @ arr) / nk_safe[:, None]
    covs = np.empty((K, d, d), dtype=np.float64)
    eye = reg * np.eye(d)
    for k in range(K):
        diff = arr - means[k]
        covs[k] = (diff.T * g[:, k]) @ diff / nk_safe[k] + eye
    return weights, means, covs


def fit_gmm(X, K, max_iter=80, tol=1e-5, seed=0):
    """Fit a K-component full-covariance GMM via EM.
    Returns dict with keys: 'weights', 'means', 'covs', 'gamma', 'log_lik', 'history'.
    """
    arr = np.asarray(X, dtype=np.float64)
    n, d = arr.shape
    rng = np.random.default_rng(seed)

    # k-means++ style deterministic seeding for initial means
    means = np.empty((K, d), dtype=np.float64)
    means[0] = arr[int(rng.integers(0, n))]
    for k in range(1, K):
        d2 = np.min(np.sum((arr[:, None, :] - means[None, :k, :]) ** 2, axis=2), axis=1)
        total = float(np.sum(d2))
        probs = d2 / total if total > 0.0 else np.full(n, 1.0 / n)
        means[k] = arr[int(rng.choice(n, p=probs))]

    weights = np.full(K, 1.0 / K, dtype=np.float64)
    base_cov = np.atleast_2d(np.cov(arr, rowvar=False)) + 1e-4 * np.eye(d)
    covs = np.array([base_cov.copy() for _ in range(K)], dtype=np.float64)

    history = []
    gamma, ll = e_step(arr, weights, means, covs)
    history.append(ll)
    for _ in range(max_iter):
        weights, means, covs = m_step(arr, gamma, reg=1e-5)
        gamma, ll = e_step(arr, weights, means, covs)
        history.append(ll)
        if abs(history[-1] - history[-2]) < tol:
            break

    return {
        "weights": weights,
        "means": means,
        "covs": covs,
        "gamma": gamma,
        "log_lik": float(history[-1]),
        "history": history,
    }


def gmm_bic(log_lik, n, K, d):
    """Bayesian Information Criterion for a K-component d-dimensional full-covariance GMM.
    BIC = -2 * log_lik + num_params * log(n).
    """
    num_params = (K - 1) + K * d + K * d * (d + 1) // 2
    return float(-2.0 * log_lik + num_params * math.log(n))
