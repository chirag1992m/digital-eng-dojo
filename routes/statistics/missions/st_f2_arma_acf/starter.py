"""Time series fundamentals: ACF, Yule-Walker PACF, AR(p) fitting, and recursive forecasting."""
import numpy as np


def acf(x, max_lag):
    """Return biased sample autocorrelation array of length max_lag + 1 (lags 0..max_lag)."""
    # TODO 1: center x and compute gamma(k) / gamma(0) with denominator sum((x - mean)^2).
    raise NotImplementedError


def pacf_yule_walker(x, max_lag):
    """Return partial autocorrelation array of length max_lag + 1 via Yule-Walker Toeplitz solves."""
    # TODO 2: pacf[0] = 1.0; for k = 1..max_lag, solve Toeplitz R_k @ phi = r[1:k+1] and take phi[-1].
    raise NotImplementedError


def fit_ar(x, p):
    """Fit AR(p): x_t = intercept + sum_{k=1}^p coeffs[k-1] * x_{t-k} + eps_t.

    Returns (coeffs, intercept, sigma2) where coeffs has shape (p,) ordered [phi_1, ..., phi_p].
    """
    # TODO 3: estimate coeffs, intercept, and innovation variance sigma2 via Yule-Walker or OLS.
    raise NotImplementedError


def forecast_ar(x, coeffs, intercept, steps):
    """Return 1D array of length `steps` with recursive multi-step AR(p) forecasts."""
    # TODO 4: recursively predict x_{T+1}, ..., x_{T+steps} feeding each prediction back as lag 1.
    raise NotImplementedError
