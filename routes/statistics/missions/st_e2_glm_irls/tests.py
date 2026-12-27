import numpy as np
from stat_lab.math_utils import sigmoid


def test_irls_logistic_mle(m):
    """irls_logistic satisfies the score equation X'(y - mu) = 0 and matches true parameters"""
    rng = np.random.default_rng(0)
    n = 1200
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    true_beta = np.array([-0.5, 1.3, -0.9])
    y = (rng.random(n) < sigmoid(X @ true_beta)).astype(np.float64)
    beta, se, dev = m.irls_logistic(X, y)
    mu = sigmoid(X @ beta)
    grad = X.T @ (y - mu)
    assert np.max(np.abs(grad)) < 1e-6, f"logistic score equation not zero: max |grad| = {np.max(np.abs(grad)):.2e}"
    assert np.allclose(beta, true_beta, atol=0.28), f"estimated beta {beta} too far from {true_beta}"
    assert se.shape == (3,) and np.all(se > 0) and np.all(se < 0.2), f"unexpected SEs: {se}"
    want_dev = -2.0 * np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu))
    assert abs(dev - want_dev) < 1e-6, f"deviance {dev:.4f} != expected {want_dev:.4f}"


def test_irls_poisson_mle(m):
    """irls_poisson satisfies the Poisson score equation X'(y - exp(X beta)) = 0"""
    rng = np.random.default_rng(1)
    n = 1000
    X = np.column_stack([np.ones(n), rng.uniform(-1.0, 1.5, size=n), rng.normal(0.0, 0.5, size=n)])
    true_beta = np.array([0.6, 0.9, -0.5])
    y = rng.poisson(np.exp(X @ true_beta)).astype(np.float64)
    beta, se, dev = m.irls_poisson(X, y)
    mu = np.exp(X @ beta)
    grad = X.T @ (y - mu)
    assert np.max(np.abs(grad)) < 1e-5, f"Poisson score equation not zero: max |grad| = {np.max(np.abs(grad)):.2e}"
    assert np.allclose(beta, true_beta, atol=0.18), f"estimated beta {beta} too far from {true_beta}"
    assert se.shape == (3,) and np.all(se > 0), f"unexpected SEs: {se}"
    assert dev > 0 and abs(dev / (n - 3) - 1.0) < 0.25, f"expected Poisson deviance/(n-p) ~ 1, got {dev / (n - 3):.3f}"


def test_irls_fast_convergence(m):
    """irls_logistic converges within 10 Newton steps"""
    rng = np.random.default_rng(2)
    n = 400
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    y = (rng.random(n) < sigmoid(X @ np.array([0.2, 1.1, -0.8]))).astype(np.float64)
    b10, _, d10 = m.irls_logistic(X, y, max_iter=10)
    b25, _, d25 = m.irls_logistic(X, y, max_iter=25)
    assert np.allclose(b10, b25, atol=1e-6) and abs(d10 - d25) < 1e-6, "IRLS should converge within 10 iterations"


def test_dispersion_estimate(m):
    """dispersion_estimate is ~1 for pure Poisson and >>1 under Negative-Binomial overdispersion"""
    rng = np.random.default_rng(3)
    n = 1500
    x = rng.uniform(-1.0, 1.5, size=n)
    X = np.column_stack([np.ones(n), x])
    mu_true = np.exp(0.8 + 0.7 * x)

    y_pois = rng.poisson(mu_true).astype(np.float64)
    bp, _, _ = m.irls_poisson(X, y_pois)
    phi_pois = m.dispersion_estimate(y_pois, np.exp(X @ bp), 2)
    assert 0.85 < phi_pois < 1.15, f"pure Poisson dispersion should be ~1.0, got {phi_pois:.3f}"

    # Overdispersed Negative Binomial (Gamma-Poisson mixture with alpha = 0.8)
    alpha = 0.8
    lam = rng.gamma(shape=1.0 / alpha, scale=alpha * mu_true)
    y_nb = rng.poisson(lam).astype(np.float64)
    bn, _, _ = m.irls_poisson(X, y_nb)
    phi_nb = m.dispersion_estimate(y_nb, np.exp(X @ bn), 2)
    assert phi_nb > 2.2, f"overdispersed counts should yield phi >> 1, got {phi_nb:.3f}"
