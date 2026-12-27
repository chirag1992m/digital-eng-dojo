import math
import numpy as np


def test_e_step_responsibilities_and_ll(m):
    """e_step returns normalized responsibilities and exact mixture log-likelihood"""
    X = np.array([[0.0, 0.0], [5.0, 5.0], [0.2, -0.1]], dtype=np.float64)
    weights = np.array([0.4, 0.6])
    means = np.array([[0.0, 0.0], [5.0, 5.0]])
    covs = np.array([np.eye(2), np.eye(2)])
    gamma, ll = m.e_step(X, weights, means, covs)
    assert gamma.shape == (3, 2)
    assert np.allclose(np.sum(gamma, axis=1), 1.0, atol=1e-12), "responsibilities must sum to 1 per row"
    assert gamma[0, 0] > 0.9999 and gamma[1, 1] > 0.9999
    # Exact log-likelihood of point 0 under component 0 (component 1 is exp(-25) negligible)
    p0 = 0.4 / (2.0 * math.pi) + 0.6 * math.exp(-25.0) / (2.0 * math.pi)
    p1 = 0.4 * math.exp(-25.0) / (2.0 * math.pi) + 0.6 / (2.0 * math.pi)
    p2 = (0.4 * math.exp(-0.5 * (0.04 + 0.01)) + 0.6 * math.exp(-0.5 * (4.8 ** 2 + 5.1 ** 2))) / (2.0 * math.pi)
    want_ll = math.log(p0) + math.log(p1) + math.log(p2)
    assert abs(ll - want_ll) < 1e-10, f"got log_lik={ll:.6f}, expected {want_ll:.6f}"


def test_m_step_exact_updates(m):
    """m_step recovers exact component weights, means, and weighted covariances"""
    X = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0], [10.0, 14.0]], dtype=np.float64)
    gamma = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    w, mu, cov = m.m_step(X, gamma, reg=1e-6)
    assert np.allclose(w, [0.5, 0.5], atol=1e-12)
    assert np.allclose(mu, [[1.0, 0.0], [10.0, 12.0]], atol=1e-12)
    assert np.allclose(cov[0], [[1.0 + 1e-6, 0.0], [0.0, 1e-6]], atol=1e-10)
    assert np.allclose(cov[1], [[1e-6, 0.0], [0.0, 4.0 + 1e-6]], atol=1e-10)


def test_fit_gmm_monotonic_and_recovery(m):
    """fit_gmm climbs log-likelihood monotonically and recovers elliptical clusters"""
    rng = np.random.default_rng(11)
    cov_true = np.array([[2.0, 1.7], [1.7, 1.6]])
    X0 = rng.multivariate_normal([-2.0, 1.0], cov_true, size=150)
    X1 = rng.multivariate_normal([2.0, -1.0], cov_true, size=150)
    X = np.vstack([X0, X1])
    fit = m.fit_gmm(X, K=2, max_iter=80, tol=1e-6, seed=0)
    hist = fit["history"]
    assert len(hist) >= 3
    diffs = np.diff(hist)
    assert np.all(diffs >= -1e-5), f"EM log-likelihood decreased by {float(np.min(diffs)):.2e}"
    assert hist[-1] > hist[0], "log-likelihood must improve over EM iterations"
    preds = np.argmax(fit["gamma"], axis=1)
    y_true = np.array([0] * 150 + [1] * 150)
    acc = max(float(np.mean(preds == y_true)), float(np.mean(preds != y_true)))
    assert acc > 0.95, f"expected >95% cluster recovery on well-separated ellipses, got {100*acc:.1f}%"


def test_gmm_bic_formula(m):
    """gmm_bic counts (K-1) + K*d + K*d*(d+1)//2 free parameters accurately"""
    # For K=3, d=2: 2 + 6 + 9 = 17 parameters
    ll, n = -500.0, 300
    want = -2.0 * ll + 17 * math.log(n)
    got = m.gmm_bic(ll, n, K=3, d=2)
    assert abs(got - want) < 1e-10, f"got BIC={got:.6f}, expected {want:.6f}"
    # For K=2, d=3: 1 + 6 + 12 = 19 parameters
    want3 = -2.0 * ll + 19 * math.log(n)
    assert abs(m.gmm_bic(ll, n, K=2, d=3) - want3) < 1e-10
