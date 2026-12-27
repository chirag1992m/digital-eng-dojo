import math
import numpy as np


def digamma(z):
    """Accurate pure-Python digamma function psi(z) = d/dz log Gamma(z) for z > 0 (< 1e-12 error)."""
    z = float(z)
    res = 0.0
    while z < 8.0:
        res -= 1.0 / z
        z += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    return res + math.log(z) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0)))
    )


def trigamma(z):
    """Accurate pure-Python trigamma function psi_1(z) = d^2/dz^2 log Gamma(z) for z > 0 (< 1e-12 error)."""
    z = float(z)
    res = 0.0
    while z < 8.0:
        res += 1.0 / (z * z)
        z += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    return res + inv + 0.5 * inv2 + inv * inv2 * (
        1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 * (1.0 / 30.0 - inv2 * 5.0 / 66.0)))
    )


def cramer_rao_se(observed_fisher):
    """Standard error(s) from scalar or matrix Fisher information: 1/sqrt(I) or sqrt(diag(inv(I)))."""
    arr = np.asarray(observed_fisher, dtype=np.float64)
    if arr.ndim == 0:
        return float(1.0 / math.sqrt(float(arr)))
    cov = np.linalg.inv(arr)
    return np.sqrt(np.diag(cov))


def poisson_mle(x):
    """Closed-form Poisson MLE.
    Returns dict with keys: 'lam', 'log_lik', 'fisher_info', 'se'.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    lam = float(np.mean(arr))
    log_fact = sum(math.lgamma(float(v) + 1.0) for v in arr)
    if lam == 0.0:
        log_lik = 0.0
        fisher_info = float("inf")
        se = 0.0
    else:
        log_lik = float(np.sum(arr) * math.log(lam) - n * lam - log_fact)
        fisher_info = float(n / lam)
        se = cramer_rao_se(fisher_info)
    return {"lam": lam, "log_lik": log_lik, "fisher_info": fisher_info, "se": se}


def gamma_mle(x, tol=1e-9, max_iter=50):
    """Numerical MLE for Gamma(shape=k, scale=theta) with density x^(k-1) exp(-x/theta) / (Gamma(k) theta^k).
    Uses Newton-Raphson on log(k) - digamma(k) = log(mean(x)) - mean(log(x)) and theta = mean(x) / k.
    Returns (k, theta, fisher_info_2x2).
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    mean_x = float(np.mean(arr))
    s = math.log(mean_x) - float(np.mean(np.log(arr)))
    k = (3.0 - s + math.sqrt((s - 3.0) ** 2 + 24.0 * s)) / (12.0 * s)
    for _ in range(max_iter):
        g = math.log(k) - digamma(k) - s
        gp = 1.0 / k - trigamma(k)
        step = g / gp
        k_next = k - step
        if k_next <= 0.0:
            k_next = 0.5 * k
        k = k_next
        if abs(step) < tol:
            break
    theta = mean_x / k
    fisher = n * np.array(
        [[trigamma(k), 1.0 / theta], [1.0 / theta, k / (theta * theta)]],
        dtype=np.float64,
    )
    return float(k), float(theta), fisher
