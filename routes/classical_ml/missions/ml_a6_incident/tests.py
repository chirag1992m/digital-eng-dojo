import numpy as np


def _shifted(seed=0, n=200, offset=500.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, 3))
    w = np.array([4.0, -3.0, 2.0])
    return X, X @ w + offset + rng.normal(0.0, 1.0, size=n), w


def test_ridge_leaves_intercept_alone(m):
    """fit_ridge_shifted never shrinks the intercept, even with targets near 500"""
    X, y, _ = _shifted()
    w, b = m.fit_ridge_shifted(X, y, lam=20.0)
    bias = float(np.mean(X @ w + b - y))
    assert abs(bias) < 1e-6, f"mean residual should be exactly 0 with an unpenalized intercept, got {bias:.2f}"
    w2, b2 = m.fit_ridge_shifted(X, y + 1000.0, lam=20.0)
    assert np.allclose(w, w2, atol=1e-6) and abs(b2 - b - 1000.0) < 1e-5, "shifting y must only shift the intercept"


def test_ridge_still_shrinks_weights(m):
    """fit_ridge_shifted still shrinks the weights as lam grows"""
    X, y, _ = _shifted(seed=1, offset=0.0)
    w0, _ = m.fit_ridge_shifted(X, y, lam=0.0)
    w1, _ = m.fit_ridge_shifted(X, y, lam=200.0)
    assert np.linalg.norm(w1) < 0.7 * np.linalg.norm(w0)


def test_scaled_gd_transforms_test_rows(m):
    """train_scaled_gd applies the training mean and std to X_test"""
    rng = np.random.default_rng(2)
    scale, shift = np.array([1.0, 400.0]), np.array([0.0, 3000.0])
    X = rng.normal(0.0, 1.0, size=(300, 2)) * scale + shift
    y = 2.0 * X[:, 0] + 0.01 * X[:, 1] + 5.0
    pred = m.train_scaled_gd(X[:200], y[:200], X[200:], lr=0.2, steps=400)
    err = float(np.sqrt(np.mean((pred - y[200:]) ** 2)))
    assert err < 0.05, f"expected a near-exact fit on held-out rows, got RMSE {err:.1f} (was X_test scaled?)"


def test_softmax_survives_confident_logits(m):
    """softmax_probs stays finite for logits past 710 and matches the naive formula on small ones"""
    with np.errstate(all="ignore"):
        P = m.softmax_probs(np.array([[1000.0, 990.0, 0.0], [-900.0, -901.0, -950.0]]))
        small = m.softmax_probs(np.array([[0.2, -1.0, 0.7]]))
    assert np.all(np.isfinite(P)), f"overflow produced non-finite probabilities: {P}"
    assert np.allclose(P.sum(axis=1), 1.0)
    assert abs(P[0, 0] - 1.0 / (1.0 + np.exp(-10.0))) < 1e-9
    e = np.exp(np.array([0.2, -1.0, 0.7]))
    assert np.allclose(small[0], e / e.sum())
