import numpy as np
from stat_lab.datasets import make_confounded_observational


def test_naive_and_ipw(m):
    """naive_ate is confounded while ipw_hajek removes confounding given true propensities"""
    X, A, Y, p_true, _ = make_confounded_observational(n=3000, true_ate=2.0, seed=0)
    naive = m.naive_ate(Y, A)
    ipw = m.ipw_hajek(Y, A, p_true)
    assert abs(naive - 2.0) > 1.0, f"expected strong confounding bias in naive ATE, got {naive:.3f}"
    assert abs(ipw - 2.0) < 0.25, f"Hajek IPW should recover true ATE ~2.0, got {ipw:.3f}"


def test_ipw_hajek_shift_invariance(m):
    """Hajek IPW is exact and invariant to adding a constant shift to Y"""
    rng = np.random.default_rng(1)
    n = 200
    e = rng.uniform(0.2, 0.8, size=n)
    A = (rng.random(n) < e).astype(np.float64)
    Y = rng.normal(0.0, 1.0, size=n) + 1.5 * A
    a1 = m.ipw_hajek(Y, A, e)
    a2 = m.ipw_hajek(Y + 100.0, A, e)
    assert abs(a1 - a2) < 1e-8, f"Hajek IPW must be shift-invariant (unlike raw Horvitz-Thompson): {a1} vs {a2}"


def test_outcome_regression_ate(m):
    """outcome_regression_ate fits separate A=1 and A=0 models and recovers ATE"""
    X, A, Y, _, _ = make_confounded_observational(n=2500, true_ate=2.0, seed=2)
    X_full = np.column_stack([X, X[:, 0] ** 2])
    ate, mu1, mu0 = m.outcome_regression_ate(X_full, A, Y)
    assert mu1.shape == (len(Y),) and mu0.shape == (len(Y),)
    assert abs(ate - 2.0) < 0.15, f"well-specified outcome regression should recover ~2.0, got {ate:.3f}"
    assert abs(ate - np.mean(mu1 - mu0)) < 1e-10


def test_aipw_doubly_robust(m):
    """aipw_ate stays unbiased when either the outcome model or the propensity model is wrong"""
    X, A, Y, p_true, _ = make_confounded_observational(n=4000, true_ate=2.0, seed=3)
    X_good = np.column_stack([X, X[:, 0] ** 2])
    X_bad = np.column_stack([X[:, 0] ** 2, X[:, 1], X[:, 2]])

    # Case 1: right propensity, wrong outcome model
    bad_or, mu1_bad, mu0_bad = m.outcome_regression_ate(X_bad, A, Y)
    ate_dr1, se_dr1 = m.aipw_ate(Y, A, p_true, mu1_bad, mu0_bad)
    assert abs(bad_or - 2.0) > 0.8, "sanity check: misspecified outcome model should be biased"
    assert abs(ate_dr1 - 2.0) < 0.2, f"AIPW failed under outcome misspecification: {ate_dr1:.3f}"
    assert 0.01 < se_dr1 < 0.25, f"unexpected AIPW SE: {se_dr1:.4f}"

    # Case 2: wrong propensity (constant), right outcome model
    _, mu1_good, mu0_good = m.outcome_regression_ate(X_good, A, Y)
    e_bad = np.full(len(Y), np.mean(A))
    bad_ipw = m.ipw_hajek(Y, A, e_bad)
    ate_dr2, se_dr2 = m.aipw_ate(Y, A, e_bad, mu1_good, mu0_good)
    assert abs(bad_ipw - 2.0) > 1.0, "sanity check: misspecified IPW should be biased"
    assert abs(ate_dr2 - 2.0) < 0.15, f"AIPW failed under propensity misspecification: {ate_dr2:.3f}"
    assert 0.01 < se_dr2 < 0.2, f"unexpected AIPW SE: {se_dr2:.4f}"
