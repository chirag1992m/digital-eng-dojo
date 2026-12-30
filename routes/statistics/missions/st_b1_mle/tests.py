import math
import numpy as np


def test_digamma_trigamma(m):
    """digamma and trigamma match known exact constants to < 1e-11"""
    gamma_euler = 0.5772156649015329
    assert abs(m.digamma(1.0) + gamma_euler) < 1e-11, f"psi(1) = {m.digamma(1.0)}, expected {-gamma_euler}"
    assert abs(m.digamma(0.5) + gamma_euler + 2.0 * math.log(2.0)) < 1e-11
    assert abs(m.trigamma(1.0) - math.pi ** 2 / 6.0) < 1e-11, f"psi_1(1) = {m.trigamma(1.0)}, expected pi^2/6"
    assert abs(m.trigamma(2.0) - (math.pi ** 2 / 6.0 - 1.0)) < 1e-11


def test_poisson_mle(m):
    """poisson_mle returns exact rate, log-likelihood, observed Fisher info, and Wald SE"""
    x = np.array([2, 4, 3, 5, 1, 3, 4, 2], dtype=np.float64)
    res = m.poisson_mle(x)
    assert abs(res["lam"] - 3.0) < 1e-12, f"expected lam=3.0, got {res['lam']}"
    want_ll = sum(v * math.log(3.0) - 3.0 - math.lgamma(v + 1.0) for v in x)
    assert abs(res["log_lik"] - want_ll) < 1e-10, f"log_lik={res['log_lik']}, expected {want_ll}"
    assert abs(res["fisher_info"] - 8.0 / 3.0) < 1e-10, f"fisher_info={res['fisher_info']}, expected {8.0/3.0}"
    assert abs(res["se"] - math.sqrt(3.0 / 8.0)) < 1e-10, f"se={res['se']}, expected {math.sqrt(3.0/8.0)}"


def test_cramer_rao_se(m):
    """cramer_rao_se handles both scalar and 2x2 Fisher information matrices"""
    assert abs(m.cramer_rao_se(25.0) - 0.2) < 1e-12
    F = np.array([[10.0, 2.0], [2.0, 5.0]], dtype=np.float64)
    se = m.cramer_rao_se(F)
    want = np.sqrt(np.diag(np.linalg.inv(F)))
    assert np.allclose(se, want, atol=1e-12), f"got {se}, expected {want}"


def test_gamma_mle_score_zero(m):
    """gamma_mle drives both score equations to zero and recovers true parameters"""
    rng = np.random.default_rng(42)
    x = rng.gamma(shape=2.5, scale=1.8, size=2000)
    k, theta, F = m.gamma_mle(x)
    s = math.log(np.mean(x)) - float(np.mean(np.log(x)))
    score_k = math.log(k) - m.digamma(k) - s
    assert abs(score_k) < 1e-8, f"profile score at k={k} is {score_k:.2e}, expected ~0"
    assert abs(k * theta - np.mean(x)) < 1e-9, "k * theta must equal sample mean"
    assert abs(k - 2.5) < 0.2 and abs(theta - 1.8) < 0.2, f"got k={k:.3f}, theta={theta:.3f}"


def test_gamma_fisher_matrix(m):
    """gamma_mle returns symmetric positive-definite 2x2 Fisher matrix matching second derivatives"""
    rng = np.random.default_rng(7)
    x = rng.gamma(shape=1.5, scale=2.0, size=200)
    k, theta, F = m.gamma_mle(x)
    assert F.shape == (2, 2), f"expected (2, 2), got {F.shape}"
    assert np.allclose(F, F.T, atol=1e-12), "Fisher matrix must be symmetric"
    want_F = 200.0 * np.array([[m.trigamma(k), 1.0 / theta], [1.0 / theta, k / (theta ** 2)]])
    assert np.allclose(F, want_F, rtol=1e-8), f"Fisher matrix mismatch:\n{F}\nvs\n{want_F}"
    se = m.cramer_rao_se(F)
    assert se.shape == (2,) and np.all(se > 0)
