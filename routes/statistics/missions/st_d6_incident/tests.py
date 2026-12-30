import math
import numpy as np
from stat_lab.math_utils import logsumexp


def test_lognormal_mh_unbiased_gamma(m):
    """lognormal_mh includes the Hastings Jacobian correction and matches Gamma(3, 0.5) mean 6.0"""
    shape, rate = 3.0, 0.5
    log_gamma_target = lambda x: (shape - 1.0) * math.log(x) - rate * x if x > 0.0 else -math.inf
    samples, acc = m.lognormal_mh(log_gamma_target, x0=5.0, sigma=0.5, n_steps=6000, seed=0, burn_in=400)
    mean = float(np.mean(samples))
    assert 0.25 < acc < 0.85, f"unexpected acceptance rate {acc:.3f}"
    assert abs(mean - 6.0) < 0.45, (
        f"posterior mean is {mean:.2f}, expected 6.00 (without the Hastings correction +log(x_prop)-log(x) it collapses to ~4.00)"
    )


def test_split_rhat_catches_stuck_modes_and_drift(m):
    """compute_split_rhat flags chains stuck in separate modes and chains drifting together"""
    rng = np.random.default_rng(12)
    converged = rng.normal(0.0, 1.0, size=(4, 1000))
    r_ok = m.compute_split_rhat(converged)
    assert 0.99 <= r_ok < 1.03, f"converged chains should give split-R-hat ~ 1.0, got {r_ok:.4f}"

    stuck = rng.normal(0.0, 0.5, size=(4, 1000))
    stuck[:2] -= 3.0
    stuck[2:] += 3.0
    r_stuck = m.compute_split_rhat(stuck)
    assert r_stuck > 3.0, f"chains stuck in two separate modes gave R-hat = {r_stuck:.3f}; check B = n * var(means)"

    trend = np.linspace(-3.0, 3.0, 1000)
    drifting = trend[None, :] + rng.normal(0.0, 0.5, size=(4, 1000))
    r_drift = m.compute_split_rhat(drifting)
    assert r_drift > 1.6, f"drifting non-stationary chains gave R-hat = {r_drift:.3f}; did you split each chain in half?"


def test_waic_penalizes_overfitting(m):
    """select_model_waic subtracts p_waic and prefers the true quadratic over an overfit degree-10 model"""
    # Exact analytical check on a small matrix
    rng = np.random.default_rng(5)
    ll = rng.normal(-2.0, 0.8, size=(200, 15))
    want = float(np.sum(logsumexp(ll, axis=0) - math.log(200)) - np.sum(np.var(ll, axis=0, ddof=1)))
    got = m.select_model_waic(ll)
    assert abs(got - want) < 1e-6, f"expected elpd_waic = {want:.4f}, got {got:.4f} (did you subtract p_waic?)"

    # Bayesian polynomial regression: true degree 2 vs overfit degree 10 on N = 24 points
    x = np.linspace(-1.5, 1.5, 24)
    sigma_y = 0.5
    y = 1.0 - 0.8 * x + 1.4 * (x ** 2) + rng.normal(0.0, sigma_y, size=x.size)

    def poly_ll(deg):
        xs = x / 1.5
        raw = np.vstack([xs ** k for k in range(deg + 1)]).T
        q_mat, _ = np.linalg.qr(raw)
        Phi = q_mat * math.sqrt(x.size)
        prec = 0.01 * np.eye(deg + 1) + (Phi.T @ Phi) / (sigma_y ** 2)
        cov = np.linalg.inv(prec)
        mean = cov @ (Phi.T @ y) / (sigma_y ** 2)
        draws = rng.multivariate_normal(mean, cov, size=400)
        resid = y[None, :] - draws @ Phi.T
        return -0.5 * math.log(2.0 * math.pi * sigma_y * sigma_y) - 0.5 * (resid / sigma_y) ** 2

    score_2 = m.select_model_waic(poly_ll(2))
    score_10 = m.select_model_waic(poly_ll(10))
    assert score_2 > score_10, f"WAIC should prefer true degree-2 ({score_2:.2f}) over overfit degree-10 ({score_10:.2f})"
