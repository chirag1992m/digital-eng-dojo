import numpy as np


def test_bias_variance_exact_identity(m):
    """bias_variance_decompose satisfies E[(y - f_hat)^2] == bias^2 + var + noise_var"""
    rng = np.random.default_rng(7)
    y_true = rng.normal(0.0, 2.0, size=35)
    preds = y_true[None, :] + 0.6 + rng.normal(0.0, 0.8, size=(60, 35))
    noise_var = 0.25
    b2, var, tot = m.bias_variance_decompose(preds, y_true, noise_var=noise_var)
    emp_noiseless = float(np.mean((preds - y_true[None, :]) ** 2))
    assert abs((b2 + var) - emp_noiseless) < 1e-10, f"bias2 + var ({b2 + var}) != noiseless MSE ({emp_noiseless})"
    assert abs(tot - (b2 + var + noise_var)) < 1e-10, f"total_mse ({tot}) != bias2 + var + noise_var"
    assert b2 > 0.0 and var > 0.0


def test_bias_variance_extremes(m):
    """pure-bias constant estimator has zero variance; unbiased estimator has zero bias^2"""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    const_preds = np.tile(y_true + 1.5, (20, 1))
    b2, var, tot = m.bias_variance_decompose(const_preds, y_true, noise_var=0.1)
    assert abs(b2 - 2.25) < 1e-12 and abs(var) < 1e-12 and abs(tot - 2.35) < 1e-12

    unbiased = np.vstack([y_true - 2.0, y_true + 2.0])
    b2_u, var_u, tot_u = m.bias_variance_decompose(unbiased, y_true, noise_var=0.0)
    assert abs(b2_u) < 1e-12 and abs(var_u - 4.0) < 1e-12 and abs(tot_u - 4.0) < 1e-12


def test_min_norm_ridge_underparameterized(m):
    """min_norm_ridge matches exact closed-form ridge in underparameterized p < n regime"""
    rng = np.random.default_rng(11)
    X_tr = rng.normal(0.0, 1.0, size=(50, 6))
    w_true = np.array([2.0, -1.5, 0.8, 0.0, 1.2, -0.5])
    y_tr = X_tr @ w_true + rng.normal(0.0, 0.2, size=50)
    X_te = rng.normal(0.0, 1.0, size=(20, 6))
    for lam in (1e-8, 0.5, 5.0):
        got = m.min_norm_ridge(X_tr, y_tr, X_te, lam=lam)
        w_ref = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(6), X_tr.T @ y_tr)
        want = X_te @ w_ref
        assert got.shape == (20,)
        assert np.allclose(got, want, atol=1e-8), f"underparameterized mismatch at lam={lam}"


def test_min_norm_ridge_overparameterized_min_norm(m):
    """min_norm_ridge interpolates y_tr and matches dual min-norm ridge when p > n"""
    rng = np.random.default_rng(19)
    X_tr = rng.normal(0.0, 1.0, size=(15, 60))
    y_tr = rng.normal(0.0, 1.0, size=15)
    X_te = rng.normal(0.0, 1.0, size=(12, 60))

    fit_tr = m.min_norm_ridge(X_tr, y_tr, X_tr, lam=1e-10)
    assert np.allclose(fit_tr, y_tr, atol=1e-6), "overparameterized solver failed to interpolate training data"

    lam = 0.25
    got = m.min_norm_ridge(X_tr, y_tr, X_te, lam=lam)
    w_dual = X_tr.T @ np.linalg.solve(X_tr @ X_tr.T + lam * np.eye(15), y_tr)
    want = X_te @ w_dual
    assert np.allclose(got, want, atol=1e-8), "overparameterized ridge did not match minimum-norm dual solution"


def test_min_norm_ridge_rank_deficient_zero_lam(m):
    """min_norm_ridge handles rank-deficient features and lam=0 without NaN or Inf"""
    rng = np.random.default_rng(23)
    base = rng.normal(0.0, 1.0, size=(20, 4))
    X_tr = np.hstack([base, base])  # rank 4, width 8
    y_tr = base @ np.array([1.0, -2.0, 0.5, 1.5])
    X_te = rng.normal(0.0, 1.0, size=(10, 8))
    got = m.min_norm_ridge(X_tr, y_tr, X_te, lam=0.0)
    want = X_te @ (np.linalg.pinv(X_tr) @ y_tr)
    assert np.all(np.isfinite(got))
    assert np.allclose(got, want, atol=1e-8)


def test_random_relu_features_exact(m):
    """random_relu_features computes elementwise max(0, X @ W + b)"""
    X = np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, -1.0]])
    W = np.array([[1.0, -1.0, 0.5], [0.5, 1.0, -0.5]])
    b = np.array([-0.5, 0.25, 0.0])
    got = m.random_relu_features(X, W, b)
    want = np.maximum(0.0, X @ W + b)
    assert got.shape == (3, 3)
    assert np.all(got >= 0.0)
    assert np.allclose(got, want, atol=1e-12)
