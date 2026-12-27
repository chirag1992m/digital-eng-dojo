import numpy as np
from stat_lab.math_utils import sigmoid


def irls_logistic(X, y, max_iter=25, tol=1e-8):
    """Fit logistic regression via Iteratively Reweighted Least Squares (IRLS)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = np.clip(sigmoid(eta), 1e-12, 1.0 - 1e-12)
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        z = eta + (y - mu) / w
        fisher = (X * w[:, None]).T @ X
        beta_new = np.linalg.solve(fisher, X.T @ (w * z))
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = np.clip(sigmoid(eta), 1e-12, 1.0 - 1e-12)
    w = np.maximum(mu * (1.0 - mu), 1e-12)
    fisher = (X * w[:, None]).T @ X
    se = np.sqrt(np.diag(np.linalg.inv(fisher)))
    deviance = float(-2.0 * np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))
    return beta, se, deviance


def irls_poisson(X, y, max_iter=25, tol=1e-8):
    """Fit log-link Poisson GLM via Iteratively Reweighted Least Squares (IRLS)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    beta = np.linalg.lstsq(X, np.log(np.maximum(y, 0.0) + 0.5), rcond=None)[0]
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        w = np.maximum(mu, 1e-12)
        z = eta + (y - mu) / w
        fisher = (X * w[:, None]).T @ X
        beta_new = np.linalg.solve(fisher, X.T @ (w * z))
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = np.clip(X @ beta, -20.0, 20.0)
    mu = np.exp(eta)
    fisher = (X * np.maximum(mu, 1e-12)[:, None]).T @ X
    se = np.sqrt(np.diag(np.linalg.inv(fisher)))
    term = np.where(y > 0, y * np.log(np.maximum(y, 1e-15) / np.maximum(mu, 1e-15)), 0.0)
    deviance = float(2.0 * np.sum(term - (y - mu)))
    return beta, se, deviance


def dispersion_estimate(y, mu, p):
    """Pearson chi-square dispersion estimate sum((y - mu)^2 / mu) / (n - p)."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    n = len(y)
    return float(np.sum(((y - mu) ** 2) / np.maximum(mu, 1e-12)) / (n - p))
