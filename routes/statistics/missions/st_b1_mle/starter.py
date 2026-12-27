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
    # TODO 1: if observed_fisher is a scalar (0-D), return float 1 / sqrt(I);
    #         if it is a 2-D matrix, return 1-D numpy array sqrt(diag(inv(I))).
    raise NotImplementedError


def poisson_mle(x):
    """Closed-form Poisson MLE.
    Returns dict with keys: 'lam', 'log_lik', 'fisher_info', 'se'.
    """
    # TODO 2: compute lam = mean(x), total log-likelihood at lam, observed Fisher info n / lam,
    #         and Wald SE via cramer_rao_se(fisher_info).
    raise NotImplementedError


def gamma_mle(x, tol=1e-9, max_iter=50):
    """Numerical MLE for Gamma(shape=k, scale=theta) with density x^(k-1) exp(-x/theta) / (Gamma(k) theta^k).
    Uses Newton-Raphson on log(k) - digamma(k) = log(mean(x)) - mean(log(x)) and theta = mean(x) / k.
    Returns (k, theta, fisher_info_2x2).
    """
    # TODO 3: solve for shape k via Newton-Raphson with digamma/trigamma,
    #         compute scale theta = mean(x) / k, and build the 2x2 Fisher information matrix for (k, theta).
    raise NotImplementedError
