"""A forecasting + bandit pipeline looked brilliant offline and lost money live. There are 3 silent bugs."""
import numpy as np


def _build_lag_matrix(series, p):
    series = np.asarray(series, dtype=np.float64)
    n = len(series) - p
    X = np.empty((n, p), dtype=np.float64)
    for k in range(p):
        X[:, k] = series[p - 1 - k : len(series) - 1 - k]
    y = series[p:]
    return X, y


def evaluate_ar_forecaster(series, p=5, train_frac=0.8, seed=0):
    """Fit OLS AR(p) on an 80/20 split and return (test_r2, coeffs, intercept)."""
    X, y = _build_lag_matrix(series, p)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    split = int(len(y) * train_frac)
    tr, te = perm[:split], perm[split:]
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]

    A_tr = np.column_stack([np.ones(len(y_tr), dtype=np.float64), X_tr])
    beta, *_ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
    intercept = float(beta[0])
    coeffs = beta[1:]

    y_hat = intercept + X_te @ coeffs
    ss_res = float(np.sum((y_te - y_hat) ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return float(r2), coeffs, intercept


def check_series_correlation(x, y):
    """Return Pearson correlation between two time series to screen candidate features."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def ucb_select_arm(rewards_sum, counts, t, c=1.414):
    """Select the next arm using UCB1 given cumulative rewards, pull counts, and step t."""
    rewards_sum = np.asarray(rewards_sum, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    unpulled = np.where(counts == 0)[0]
    if len(unpulled) > 0:
        return int(unpulled[0])
    means = rewards_sum / counts
    bonus = c * np.sqrt(np.log(max(t, 2)) / max(t, 1))
    return int(np.argmax(means + bonus))
