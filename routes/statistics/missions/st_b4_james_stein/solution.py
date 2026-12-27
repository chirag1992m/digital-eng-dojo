import numpy as np


def james_stein(y, sigma2):
    """Positive-part James-Stein estimator shrinking k >= 3 means toward 0.
    shrink = max(0, 1 - (k - 2) * sigma2 / ||y||^2). For k <= 2 returns y unchanged.
    """
    arr = np.asarray(y, dtype=np.float64)
    k = len(arr)
    if k <= 2:
        return arr.copy()
    norm_sq = float(np.sum(arr * arr))
    if norm_sq <= 0.0:
        return np.zeros_like(arr)
    shrink = max(0.0, 1.0 - (k - 2) * float(sigma2) / norm_sq)
    return shrink * arr


def james_stein_grand_mean(y, sigma2):
    """Positive-part James-Stein estimator shrinking k >= 4 group means toward their grand mean y_bar.
    shrink = max(0, 1 - (k - 3) * sigma2 / sum((y - y_bar)^2)). For k <= 3 returns y unchanged.
    """
    arr = np.asarray(y, dtype=np.float64)
    k = len(arr)
    if k <= 3:
        return arr.copy()
    y_bar = float(np.mean(arr))
    diff = arr - y_bar
    ss = float(np.sum(diff * diff))
    if ss <= 0.0:
        return np.full_like(arr, y_bar)
    shrink = max(0.0, 1.0 - (k - 3) * float(sigma2) / ss)
    return y_bar + shrink * diff


def empirical_bayes_binomial(hits, trials):
    """Method-of-Moments Beta(alpha, beta) Empirical Bayes estimator for binomial counts.
    Subtracts binomial sampling variance from observed variance of p_hat = hits / trials to estimate
    the prior variance V_p of the Beta(alpha, beta) prior, then computes posterior_mean = (hits + alpha) / (trials + alpha + beta).
    Returns dict with keys: 'alpha', 'beta', 'posterior_mean'.
    """
    h = np.asarray(hits, dtype=np.float64)
    n = np.asarray(trials, dtype=np.float64)
    p_hat = h / n
    mu = float(np.sum(h) / np.sum(n))
    max_var = mu * (1.0 - mu)
    if max_var <= 1e-12:
        return {"alpha": 1.0, "beta": 1.0, "posterior_mean": np.full_like(p_hat, mu)}
    obs_var = float(np.var(p_hat, ddof=1))
    inv_n_mean = float(np.mean(1.0 / n))
    bin_var = max_var * inv_n_mean
    denom = max(1.0 - inv_n_mean, 1e-12)
    prior_var = (obs_var - bin_var) / denom
    prior_var = min(max(prior_var, 1e-4 * max_var), 0.999 * max_var)
    strength = max_var / prior_var - 1.0
    alpha = mu * strength
    beta = (1.0 - mu) * strength
    posterior_mean = (h + alpha) / (n + alpha + beta)
    return {"alpha": float(alpha), "beta": float(beta), "posterior_mean": posterior_mean}
