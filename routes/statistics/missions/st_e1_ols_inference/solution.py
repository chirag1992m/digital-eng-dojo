import numpy as np


def ols_fit(X, y):
    """Fit OLS via reduced QR decomposition."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Q, R = np.linalg.qr(X, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ y)
    residuals = y - X @ beta
    leverage = np.sum(Q * Q, axis=1)
    return beta, residuals, leverage


def hc3_se(X, residuals, leverage):
    """Classical homoskedastic SEs vs MacKinnon-White HC3 sandwich SEs."""
    X = np.asarray(X, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    leverage = np.asarray(leverage, dtype=np.float64)
    n, p = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    s2 = np.sum(residuals ** 2) / (n - p)
    se_classical = np.sqrt(np.diag(s2 * xtx_inv))
    denom = np.maximum(1.0 - leverage, 1e-12)
    weights = (residuals / denom) ** 2
    meat = (X * weights[:, None]).T @ X
    cov_hc3 = xtx_inv @ meat @ xtx_inv
    se_hc3 = np.sqrt(np.diag(cov_hc3))
    return se_classical, se_hc3


def cooks_distance(residuals, leverage, p):
    """Cook's distance D_i = (e_i^2 / (p * s^2)) * (h_ii / (1 - h_ii)^2)."""
    residuals = np.asarray(residuals, dtype=np.float64)
    leverage = np.asarray(leverage, dtype=np.float64)
    n = len(residuals)
    s2 = np.sum(residuals ** 2) / (n - p)
    denom = np.maximum(1.0 - leverage, 1e-12)
    return (residuals ** 2 / (p * s2)) * (leverage / (denom ** 2))


def vif(X):
    """Variance Inflation Factor 1 / (1 - R_j^2) for each non-intercept feature column."""
    X = np.asarray(X, dtype=np.float64)
    n, k = X.shape
    if k == 1:
        return np.ones(1, dtype=np.float64)
    out = np.empty(k, dtype=np.float64)
    ones = np.ones((n, 1), dtype=np.float64)
    for j in range(k):
        xj = X[:, j]
        others = np.hstack([ones, np.delete(X, j, axis=1)])
        _, resid, _ = ols_fit(others, xj)
        ss_res = np.sum(resid ** 2)
        ss_tot = np.sum((xj - np.mean(xj)) ** 2)
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        out[j] = 1.0 / max(1.0 - r2, 1e-12)
    return out
