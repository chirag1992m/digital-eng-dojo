import numpy as np


def test_ridge_does_not_penalize_intercept(m):
    """ridge_fit shrinks weights smoothly without shrinking a large intercept shift"""
    rng = np.random.default_rng(10)
    X = rng.normal(2.0, 1.0, size=(120, 4))
    y = X @ np.array([2.0, -1.0, 0.5, 0.0]) + 500.0 + rng.normal(0.0, 0.5, size=120)
    w_small, b_small = m.ridge_fit(X, y, lam=1.0)
    w_big, b_big = m.ridge_fit(X, y, lam=1e6)
    assert np.linalg.norm(w_big) < 1e-2, f"large lambda should shrink w near 0, got norm {np.linalg.norm(w_big)}"
    assert abs(b_big - float(np.mean(y))) < 0.2, f"intercept must NOT be shrunk toward 0: got {b_big:.2f} vs y_mean {np.mean(y):.2f}"
    # Check exact normal equations on centered data
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    want_w = np.linalg.solve(Xc.T @ Xc + 1.0 * np.eye(4), Xc.T @ yc)
    assert np.allclose(w_small, want_w, atol=1e-10), "ridge_fit w did not match centered normal equations"
    assert abs(b_small - (float(np.mean(y)) - float(np.dot(X.mean(axis=0), want_w)))) < 1e-10


def test_soft_threshold_scalar_and_array(m):
    """soft_threshold zeros values inside [-lam, lam] and shifts values outside"""
    assert m.soft_threshold(3.5, 1.0) == 2.5
    assert m.soft_threshold(-3.5, 1.0) == -2.5
    assert m.soft_threshold(0.8, 1.0) == 0.0
    assert m.soft_threshold(-0.8, 1.0) == 0.0
    arr = np.array([-4.0, -0.5, 0.0, 0.5, 4.0])
    got = m.soft_threshold(arr, 1.5)
    want = np.array([-2.5, 0.0, 0.0, 0.0, 2.5])
    assert np.allclose(got, want, atol=1e-12), f"expected {want}, got {got}"


def test_elastic_net_l1_zero_matches_ridge(m):
    """elastic_net_cd with l1_ratio=0 matches ridge_fit(X, y, n * lam)"""
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(100, 6)) + 3.0
    y = X @ np.array([2.0, -1.5, 1.0, 0.0, 0.0, 0.0]) + 15.0 + rng.normal(0.0, 0.8, size=100)
    lam = 0.25
    w_en, b_en = m.elastic_net_cd(X, y, lam=lam, l1_ratio=0.0, max_iter=500, tol=1e-10)
    w_rg, b_rg = m.ridge_fit(X, y, lam=len(X) * lam)
    assert np.allclose(w_en, w_rg, atol=1e-5), f"l1_ratio=0 mismatch vs ridge_fit: max diff {np.max(np.abs(w_en - w_rg)):.2e}"
    assert abs(b_en - b_rg) < 1e-5, f"intercept mismatch: {b_en} vs {b_rg}"


def test_lasso_kkt_optimality_and_sparsity(m):
    """elastic_net_cd with l1_ratio=1 satisfies Lasso KKT optimality and zeros out noise features"""
    rng = np.random.default_rng(12)
    X = rng.normal(0.0, 1.0, size=(120, 15))
    w_true = np.zeros(15)
    w_true[:3] = [3.0, -2.5, 2.0]
    y = X @ w_true + 4.0 + rng.normal(0.0, 1.0, size=120)
    lam = 0.35
    w, b = m.elastic_net_cd(X, y, lam=lam, l1_ratio=1.0, max_iter=600, tol=1e-10)

    # Verify exact KKT subgradient condition on centered problem
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    grad = -(Xc.T @ (yc - Xc @ w)) / len(X)
    for j in range(15):
        if abs(w[j]) > 1e-8:
            assert abs(grad[j] + lam * np.sign(w[j])) < 1e-4, f"active KKT violated at j={j}: {grad[j]}"
        else:
            assert abs(grad[j]) <= lam + 1e-4, f"inactive KKT violated at j={j}: |{grad[j]}| > {lam}"

    noise_zeros = int(np.sum(np.abs(w[3:]) < 1e-8))
    assert noise_zeros >= 9, f"expected Lasso to zero out >= 9 of 12 noise features, got {noise_zeros}"
    assert np.all(np.abs(w[:3]) > 0.5), f"Lasso dropped true signal weights: {w[:3]}"


def test_elastic_net_mixed_kkt(m):
    """elastic_net_cd with l1_ratio=0.5 satisfies exact Elastic Net KKT optimality"""
    rng = np.random.default_rng(13)
    X = rng.normal(0.0, 1.0, size=(100, 8))
    y = X @ np.array([2.5, 2.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0]) + 1.0 + rng.normal(0.0, 1.0, size=100)
    lam, alpha = 0.4, 0.5
    w, b = m.elastic_net_cd(X, y, lam=lam, l1_ratio=alpha, max_iter=600, tol=1e-10)
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    l1_pen, l2_pen = lam * alpha, lam * (1.0 - alpha)
    grad = -(Xc.T @ (yc - Xc @ w)) / len(X) + l2_pen * w
    for j in range(8):
        if abs(w[j]) > 1e-8:
            assert abs(grad[j] + l1_pen * np.sign(w[j])) < 1e-4, f"Elastic Net active KKT violated at j={j}"
        else:
            assert abs(grad[j]) <= l1_pen + 1e-4, f"Elastic Net inactive KKT violated at j={j}"
