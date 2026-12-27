import numpy as np


def _mixed(n, rng):
    """Two unit-scale signal columns and one column of large-unit noise."""
    y = rng.integers(0, 2, size=n)
    X = np.column_stack([y * 2.0 + rng.normal(0.0, 0.5, size=n), rng.normal(0.0, 0.5, size=n) - y, rng.normal(0.0, 1000.0, size=n)])
    return X, y


def test_rbf_classifier_generalizes_across_units(m):
    """fit_rbf_classifier works on held-out rows when one column has units 1000x larger"""
    rng = np.random.default_rng(0)
    X, y = _mixed(300, rng)
    s = np.where(y == 1, 1, -1)
    predict = m.fit_rbf_classifier(X[:150], s[:150])
    train, test = np.mean(predict(X[:150]) == s[:150]), np.mean(predict(X[150:]) == s[150:])
    assert test > 0.9, f"train accuracy {100 * train:.0f}% but test accuracy {100 * test:.0f}%: every row looks far from every other row"


def test_rbf_classifier_ignores_unit_choice(m):
    """fit_rbf_classifier gives the same predictions after changing a column from metres to millimetres"""
    rng = np.random.default_rng(1)
    X, y = _mixed(120, rng)
    s = np.where(y == 1, 1, -1)
    a = m.fit_rbf_classifier(X[:80], s[:80])(X[80:])
    f = np.array([1000.0, 1.0, 0.001])
    b = m.fit_rbf_classifier(X[:80] * f, s[:80])(X[80:] * f)
    assert np.array_equal(a, b), f"{np.sum(a != b)} of 40 predictions changed when only the units changed"


def test_knn_uses_every_column(m):
    """knn_predict_mixed is not dominated by the column with the largest numbers"""
    rng = np.random.default_rng(2)
    X, y = _mixed(300, rng)
    acc = float(np.mean(m.knn_predict_mixed(X[:150], y[:150], X[150:], k=5) == y[150:]))
    assert acc > 0.9, f"expected > 90% accuracy, got {100 * acc:.0f}%"


def test_gp_smooths_noisy_observations(m):
    """gp_predict_noisy averages over noise instead of passing through every point"""
    rng = np.random.default_rng(3)
    X = np.sort(rng.uniform(0.0, 10.0, size=60))[:, None]
    y = np.sin(X[:, 0]) + rng.normal(0.0, 0.3, size=60)
    Xs = np.linspace(0.5, 9.5, 100)[:, None]
    mu, var = m.gp_predict_noisy(X, y, Xs, lengthscale=1.0, noise_var=0.09)
    err = float(np.sqrt(np.mean((mu - np.sin(Xs[:, 0])) ** 2)))
    assert err < 0.25, f"RMSE to the true curve is {err:.2f}, larger than the noise itself"
    assert np.mean(var) > 0.005, "variance is almost zero although every reading is noisy"


def test_gp_interpolates_clean_data(m):
    """gp_predict_noisy with noise_var = 0 still passes through clean observations"""
    X = np.linspace(0.0, 6.0, 9)[:, None]
    mu, _ = m.gp_predict_noisy(X, np.cos(X[:, 0]), X, lengthscale=1.0, noise_var=0.0)
    assert np.allclose(mu, np.cos(X[:, 0]), atol=1e-4)
