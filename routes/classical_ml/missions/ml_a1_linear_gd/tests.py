import numpy as np


def test_ols_svd_exact_and_collinear(m):
    """ols_svd recovers exact OLS weights/intercept and handles rank-deficient features"""
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 1.0, size=(200, 3)) + np.array([2.0, -5.0, 1.0])
    w_true = np.array([1.5, -2.0, 0.75])
    b_true = 4.25
    y = X @ w_true + b_true
    w, b = m.ols_svd(X, y)
    assert w.shape == (3,), f"expected w shape (3,), got {w.shape}"
    assert np.allclose(w, w_true, atol=1e-9), f"w mismatch: {w} vs {w_true}"
    assert abs(b - b_true) < 1e-9, f"b mismatch: {b} vs {b_true}"

    # Duplicate column (rank-deficient): predictions must still be exact and finite
    X_dup = np.column_stack([X, X[:, 0]])
    w_dup, b_dup = m.ols_svd(X_dup, y)
    assert np.all(np.isfinite(w_dup)) and np.isfinite(b_dup), "rank-deficient ols_svd produced non-finite values"
    assert np.allclose(X_dup @ w_dup + b_dup, y, atol=1e-8), "rank-deficient ols_svd failed to fit exact targets"


def test_condition_number_scales_and_invariance(m):
    """condition_number measures singular value ratio of centered X and ignores constant shifts"""
    rng = np.random.default_rng(1)
    Z = rng.normal(0.0, 1.0, size=(300, 3))
    Z -= Z.mean(axis=0)
    u, _, _ = np.linalg.svd(Z, full_matrices=False)
    Q = u * np.sqrt(len(Z))
    X = Q * np.array([1.0, 4.0, 20.0]) + np.array([100.0, -50.0, 25.0])
    kappa = m.condition_number(X)
    assert abs(kappa - 20.0) < 1e-8, f"expected condition number 20.0, got {kappa:.6f}"

    # A shifted duplicate of the middle-scale column adds one zero singular value (to be ignored) and
    # leaves the extremes 1 and 20 untouched, so the ratio must stay 20.
    X_rank = np.column_stack([X, X[:, 1] + 7.0])
    kappa_rank = m.condition_number(X_rank)
    assert abs(kappa_rank - 20.0) < 1e-8, f"zero singular value should be excluded: got {kappa_rank:.6f}"


def test_gd_linear_converges_to_ols(m):
    """vanilla gd_linear decreases loss monotonically and converges to ols_svd"""
    rng = np.random.default_rng(2)
    X = rng.normal(0.0, 1.0, size=(200, 3))
    w_true = np.array([2.0, -1.5, 0.8])
    b_true = -3.0
    y = X @ w_true + b_true + rng.normal(0.0, 0.3, size=200)
    w_opt, b_opt = m.ols_svd(X, y)
    w, b, hist = m.gd_linear(X, y, lr=0.2, steps=200, momentum=0.0, nesterov=False)
    assert len(hist) == 200, f"expected 200 loss entries, got {len(hist)}"
    assert hist[-1] < hist[0], "loss did not decrease"
    assert all(hist[i + 1] <= hist[i] + 1e-12 for i in range(len(hist) - 1)), "vanilla GD loss was not monotonic"
    assert np.allclose(w, w_opt, atol=1e-4), f"GD w {w} did not converge to OLS {w_opt}"
    assert abs(b - b_opt) < 1e-4, f"GD b {b} did not converge to OLS {b_opt}"


def test_polyak_and_nesterov_beat_vanilla_gd(m):
    """Polyak and Nesterov momentum dramatically accelerate convergence on ill-conditioned data"""
    rng = np.random.default_rng(3)
    Z = rng.normal(0.0, 1.0, size=(300, 2))
    Z -= Z.mean(axis=0)
    u, _, _ = np.linalg.svd(Z, full_matrices=False)
    X = (u * np.sqrt(len(Z))) * np.array([1.0, 12.0])
    y = X @ np.array([3.0, -0.5]) + 2.0 + rng.normal(0.0, 0.2, size=300)
    w_opt, b_opt = m.ols_svd(X, y)
    opt_loss = float(0.5 * np.mean((X @ w_opt + b_opt - y) ** 2))
    lr = 0.9 / (12.0 ** 2)

    _, _, h_gd = m.gd_linear(X, y, lr=lr, steps=120, momentum=0.0, nesterov=False)
    _, _, h_poly = m.gd_linear(X, y, lr=lr, steps=120, momentum=0.9, nesterov=False)
    _, _, h_nest = m.gd_linear(X, y, lr=lr, steps=120, momentum=0.9, nesterov=True)

    gap_gd = h_gd[-1] - opt_loss
    gap_poly = h_poly[-1] - opt_loss
    gap_nest = h_nest[-1] - opt_loss
    assert gap_poly < gap_gd * 0.01, f"Polyak ({gap_poly:.3e}) should beat vanilla GD ({gap_gd:.3e}) by >100x"
    assert gap_nest < gap_gd * 0.01, f"Nesterov ({gap_nest:.3e}) should beat vanilla GD ({gap_gd:.3e}) by >100x"
    assert h_nest[5] != h_poly[5], "Nesterov and Polyak trajectories must differ (did you use lookahead?)"
