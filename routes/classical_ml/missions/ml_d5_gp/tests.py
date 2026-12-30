import math
import numpy as np


def _toy(n=25, seed=0):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0.0, 6.0, size=n))[:, None]
    return X, np.sin(X[:, 0]) + rng.normal(0.0, 0.1, size=n)


def test_rbf_kernel_values(m):
    """rbf_kernel divides squared distance by 2 * lengthscale^2 and scales by variance"""
    K = m.rbf_kernel(np.array([[0.0], [2.0]]), np.array([[0.0], [2.0], [4.0]]), lengthscale=2.0, variance=3.0)
    want = 3.0 * np.exp(-np.array([[0.0, 0.5, 2.0], [0.5, 0.0, 0.5]]))
    assert K.shape == (2, 3), f"expected shape (2, 3), got {K.shape}"
    assert np.allclose(K, want), f"got {K}"


def test_posterior_matches_conditional_gaussian(m):
    """gp_posterior matches the conditional Gaussian formula written with an explicit inverse"""
    X, y = _toy()
    Xs = np.linspace(-1.0, 8.0, 17)[:, None]
    mu, var = m.gp_posterior(X, y, Xs, lengthscale=0.9, variance=1.4, noise_var=0.03)
    K = m.rbf_kernel(X, X, 0.9, 1.4) + (0.03 + 1e-8) * np.eye(len(X))
    Ks = m.rbf_kernel(X, Xs, 0.9, 1.4)
    assert mu.shape == (17,) and var.shape == (17,), "mu and var must be 1-D with one entry per test row"
    assert np.allclose(mu, Ks.T @ np.linalg.inv(K) @ y, atol=1e-7)
    assert np.allclose(var, 1.4 - np.sum(Ks * (np.linalg.inv(K) @ Ks), axis=0), atol=1e-7)


def test_uncertainty_small_at_data_large_far_away(m):
    """gp_posterior is confident at observations and returns to the prior far from them"""
    X, y = _toy()
    mu, var = m.gp_posterior(X, y, np.vstack([X, [[100.0]]]), lengthscale=1.0, variance=1.0, noise_var=0.01)
    assert np.max(var[:-1]) < 0.02, "variance at observed points should drop to about the noise level"
    assert abs(var[-1] - 1.0) < 1e-6 and abs(mu[-1]) < 1e-6, "far from data the posterior must equal the prior: mean 0, variance 1"
    _, v0 = m.gp_posterior(X, y, X, lengthscale=5.0, variance=1.0, noise_var=1e-10)
    assert np.all(v0 >= 0.0), "round-off must not produce negative variances"


def test_log_marginal_likelihood_is_gaussian_density(m):
    """gp_log_marginal_likelihood equals the multivariate normal log density of y"""
    X, y = _toy(n=12, seed=3)
    K = m.rbf_kernel(X, X, 0.8, 1.2) + (0.05 + 1e-8) * np.eye(12)
    want = -0.5 * y @ np.linalg.inv(K) @ y - 0.5 * np.linalg.slogdet(K)[1] - 6.0 * math.log(2.0 * math.pi)
    got = m.gp_log_marginal_likelihood(X, y, 0.8, 1.2, 0.05)
    assert abs(got - want) < 1e-6, f"expected {want:.4f}, got {got:.4f}"


def test_likelihood_prefers_true_lengthscale(m):
    """gp_log_marginal_likelihood peaks near the lengthscale that generated the data"""
    rng = np.random.default_rng(5)
    X = np.linspace(0.0, 20.0, 80)[:, None]
    K = np.exp(-0.5 * (X - X.T) ** 2) + 0.05 * np.eye(80)
    y = np.linalg.cholesky(K) @ rng.normal(size=80)
    s = {l: m.gp_log_marginal_likelihood(X, y, l, 1.0, 0.05) for l in (0.1, 1.0, 6.0)}
    assert s[1.0] > s[0.1] and s[1.0] > s[6.0], f"expected the true lengthscale 1.0 to win, got {s}"
