import numpy as np


def test_ols_fit_exact(m):
    """ols_fit recovers coefficients, orthogonal residuals, and hat leverage summing to p"""
    rng = np.random.default_rng(0)
    n, p = 80, 3
    X = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    true_beta = np.array([1.5, -2.0, 0.7])
    y = X @ true_beta + rng.normal(0.0, 0.5, size=n)
    beta, resid, lev = m.ols_fit(X, y)
    want_beta = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(beta, want_beta, atol=1e-8), f"beta mismatch: {beta} vs {want_beta}"
    assert np.allclose(X.T @ resid, 0.0, atol=1e-7), "residuals must be orthogonal to every column of X"
    assert abs(np.sum(lev) - p) < 1e-8, f"leverage sum should equal p={p}, got {np.sum(lev):.4f}"
    assert np.all((lev >= 0.0) & (lev <= 1.0 + 1e-12)), "leverage must lie in [0, 1]"


def test_hc3_vs_classical(m):
    """hc3_se matches classical under homoskedasticity and widens under tail heteroskedasticity"""
    rng = np.random.default_rng(1)
    n = 1000
    x = rng.normal(0.0, 1.0, size=n)
    X = np.column_stack([np.ones(n), x])
    # Homoskedastic case: classical and HC3 should agree closely
    y_hom = 1.0 + 2.0 * x + rng.normal(0.0, 1.0, size=n)
    _, r_hom, h_hom = m.ols_fit(X, y_hom)
    se_c, se_h = m.hc3_se(X, r_hom, h_hom)
    assert np.allclose(se_c, se_h, rtol=0.18), f"under homoskedasticity SEs should agree: {se_c} vs {se_h}"

    # Strong heteroskedasticity: HC3 slope SE should be noticeably larger than classical
    y_het = 1.0 + 2.0 * x + rng.normal(0.0, np.sqrt(0.05 + x ** 4))
    _, r_het, h_het = m.ols_fit(X, y_het)
    se_c2, se_h2 = m.hc3_se(X, r_het, h_het)
    assert se_h2[1] > 1.5 * se_c2[1], f"expected HC3 slope SE >> classical under x^4 variance, got {se_h2[1]:.3f} vs {se_c2[1]:.3f}"


def test_hc3_exact_formula(m):
    """hc3_se implements the exact MacKinnon-White (1 - h_ii)^-2 weighting"""
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 5.0], [1.0, -1.0]])
    y = np.array([1.0, 2.1, 3.8, 12.5, -0.5])
    _, e, h = m.ols_fit(X, y)
    se_c, se_h = m.hc3_se(X, e, h)
    xtx_inv = np.linalg.inv(X.T @ X)
    w = (e / (1.0 - h)) ** 2
    want_h = np.sqrt(np.diag(xtx_inv @ (X.T * w @ X) @ xtx_inv))
    want_c = np.sqrt(np.diag((np.sum(e ** 2) / (len(y) - 2)) * xtx_inv))
    assert np.allclose(se_c, want_c, atol=1e-10), f"classical SE mismatch: {se_c} vs {want_c}"
    assert np.allclose(se_h, want_h, atol=1e-10), f"HC3 SE mismatch: {se_h} vs {want_h}"


def test_cooks_distance_outlier(m):
    """cooks_distance spikes dramatically on a high-leverage outlier"""
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.normal(0.0, 1.0, size=39), [6.0]])
    y = 1.0 + 2.0 * x + rng.normal(0.0, 0.4, size=40)
    y[-1] = -3.0
    X = np.column_stack([np.ones(40), x])
    _, e, h = m.ols_fit(X, y)
    d = m.cooks_distance(e, h, 2)
    assert d.shape == (40,)
    assert int(np.argmax(d)) == 39, "outlier should have the largest Cook's distance"
    assert d[39] > 1.0 and np.median(d[:-1]) < 0.05, f"expected Cook's D >> 1 for outlier, got {d[39]:.3f}"


def test_vif_collinearity(m):
    """vif returns ~1 for orthogonal features and >10 for strongly collinear features"""
    rng = np.random.default_rng(3)
    n = 300
    x1 = rng.normal(size=n)
    x2 = 0.97 * x1 + rng.normal(0.0, 0.24, size=n)
    x3 = rng.normal(size=n)
    X = np.column_stack([x1, x2, x3])
    v = m.vif(X)
    want = np.diag(np.linalg.inv(np.corrcoef(X, rowvar=False)))
    assert np.allclose(v, want, atol=1e-6), f"VIF mismatch: {v} vs {want}"
    assert v[0] > 10.0 and v[1] > 10.0, f"collinear columns should have VIF > 10, got {v[:2]}"
    assert v[2] < 1.2, f"independent column should have VIF ~ 1, got {v[2]:.3f}"
