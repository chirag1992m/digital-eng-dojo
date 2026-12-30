"""Time series fundamentals: ACF, Yule-Walker PACF, AR(p) fitting, and recursive forecasting."""
import numpy as np


def acf(x, max_lag):
    """Return biased sample autocorrelation array of length max_lag + 1 (lags 0..max_lag)."""
    x = np.asarray(x, dtype=np.float64)
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    out = np.zeros(max_lag + 1, dtype=np.float64)
    out[0] = 1.0
    if denom <= 0.0:
        return out
    for k in range(1, max_lag + 1):
        out[k] = float(np.dot(xc[:-k], xc[k:])) / denom
    return out


def pacf_yule_walker(x, max_lag):
    """Return partial autocorrelation array of length max_lag + 1 via Yule-Walker Toeplitz solves."""
    r = acf(x, max_lag)
    out = np.zeros(max_lag + 1, dtype=np.float64)
    out[0] = 1.0
    for k in range(1, max_lag + 1):
        idx = np.arange(k)
        R = r[np.abs(idx[:, None] - idx[None, :])]
        phi = np.linalg.solve(R, r[1 : k + 1])
        out[k] = float(phi[-1])
    return out


def fit_ar(x, p):
    """Fit AR(p): x_t = intercept + sum_{k=1}^p coeffs[k-1] * x_{t-k} + eps_t.

    Returns (coeffs, intercept, sigma2) where coeffs has shape (p,) ordered [phi_1, ..., phi_p].
    """
    x = np.asarray(x, dtype=np.float64)
    mu = float(np.mean(x))
    r = acf(x, p)
    idx = np.arange(p)
    R = r[np.abs(idx[:, None] - idx[None, :])]
    coeffs = np.linalg.solve(R, r[1 : p + 1])
    intercept = float(mu * (1.0 - np.sum(coeffs)))
    gamma0 = float(np.mean((x - mu) ** 2))
    sigma2 = float(max(gamma0 * (1.0 - float(np.dot(coeffs, r[1 : p + 1]))), 1e-12))
    return coeffs, intercept, sigma2


def forecast_ar(x, coeffs, intercept, steps):
    """Return 1D array of length `steps` with recursive multi-step AR(p) forecasts."""
    coeffs = np.asarray(coeffs, dtype=np.float64)
    p = len(coeffs)
    buf = list(np.asarray(x, dtype=np.float64)[-p:])
    preds = np.empty(steps, dtype=np.float64)
    for s in range(steps):
        lags = np.array([buf[-1 - k] for k in range(p)], dtype=np.float64)
        y_hat = float(intercept) + float(np.dot(coeffs, lags))
        preds[s] = y_hat
        buf.append(y_hat)
    return preds
