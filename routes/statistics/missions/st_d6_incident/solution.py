import math
import numpy as np
from stat_lab.math_utils import logsumexp


def lognormal_mh(log_target, x0, sigma, n_steps, seed=0, burn_in=200):
    """Metropolis-Hastings on a positive parameter x > 0 with multiplicative proposal x' = x * exp(N(0, sigma^2)).

    Returns (samples, accept_rate) over the `n_steps` post-burn-in draws.
    """
    rng = np.random.default_rng(seed)
    x = float(x0)
    cur_lp = float(log_target(x))
    samples = np.empty(n_steps, dtype=np.float64)
    accepts = 0

    for t in range(burn_in + n_steps):
        z = float(rng.normal(0.0, sigma))
        x_prop = x * math.exp(z)
        prop_lp = float(log_target(x_prop))
        log_hastings = math.log(x_prop) - math.log(x)
        log_alpha = prop_lp - cur_lp + log_hastings
        if math.isfinite(prop_lp) and (log_alpha >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_alpha):
            x = x_prop
            cur_lp = prop_lp
            if t >= burn_in:
                accepts += 1
        if t >= burn_in:
            samples[t - burn_in] = x

    return samples, float(accepts / max(1, n_steps))


def compute_split_rhat(chains):
    """Gelman-Rubin split-R-hat convergence diagnostic across M >= 2 chains of shape (M, N)."""
    arr = np.asarray(chains, dtype=np.float64)
    n = arr.shape[1] // 2
    halves = np.concatenate([arr[:, :n], arr[:, n:2 * n]], axis=0)
    half_means = np.mean(halves, axis=1)
    half_vars = np.var(halves, axis=1, ddof=1)
    b = n * float(np.var(half_means, ddof=1))
    w = float(np.mean(half_vars))
    if w <= 0.0:
        return 1.0 if b <= 0.0 else float("inf")
    var_hat = ((n - 1.0) / n) * w + b / n
    return float(math.sqrt(var_hat / w))


def select_model_waic(log_lik_matrix):
    """Expected log pointwise predictive density (elpd_waic = lppd - p_waic) for an (S, N) log-likelihood matrix.

    Higher is better.
    """
    ll = np.asarray(log_lik_matrix, dtype=np.float64)
    s = ll.shape[0]
    lppd = float(np.sum(logsumexp(ll, axis=0) - math.log(s)))
    p_waic = float(np.sum(np.var(ll, axis=0, ddof=1)))
    return float(lppd - p_waic)
