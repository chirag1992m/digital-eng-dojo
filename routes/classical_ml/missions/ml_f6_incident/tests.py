import numpy as np
from cml_lab.utils import rmse


def _linear(n, rng):
    X = rng.normal(size=(n, 5))
    return X, X @ np.array([2.0, -1.0, 1.0, 0.0, 0.0]) + rng.normal(0.0, 1.5, size=n)


def test_stack_distrusts_the_memorizer(m):
    """fit_stacked_ensemble gives a memorizing 1-NN little weight and predicts well on new rows"""
    rng = np.random.default_rng(0)
    X, y = _linear(600, rng)
    pred, w = m.fit_stacked_ensemble(X[:300], y[:300], X[300:])
    assert pred.shape == (300,) and len(w) == 2
    assert w[0] > 2.0 * abs(w[1]), f"ridge fits this linear target, but the weights are ridge {w[0]:.2f}, 1-NN {w[1]:.2f}"
    r = rmse(y[300:], pred)
    assert r < 1.75, f"noise level is 1.5, stacked test RMSE is {r:.2f}"


def test_target_encoding_does_not_leak(m):
    """target_encode_category carries no information about a random target on training rows"""
    rng = np.random.default_rng(1)
    cat = rng.integers(0, 400, size=600)
    y = rng.normal(5.0, 1.0, size=600)
    enc, _ = m.target_encode_category(cat, y, cat)
    c = float(np.corrcoef(enc, y)[0, 1])
    assert c < 0.2, f"the target is pure noise, but its encoding correlates with it at {c:.2f}"


def test_target_encoding_smooths_rare_categories(m):
    """target_encode_category pulls rare categories to the global mean and keeps common ones"""
    cat = np.r_[np.zeros(200, int), np.ones(200, int), [2]]
    y = np.r_[np.full(200, 1.0), np.full(200, 3.0), [50.0]]
    _, te = m.target_encode_category(cat, y, np.array([0, 1, 2, 3]), smoothing=10.0)
    g = float(np.mean(y))
    assert abs(te[0] - 1.0) < 0.1 and abs(te[1] - 3.0) < 0.1
    assert te[2] < 10.0, f"a category seen once must stay near the global mean {g:.1f}, got {te[2]:.1f}"
    assert abs(te[3] - g) < 1e-9, "an unseen category gets the global mean"


def test_drift_check_sees_shape_and_scale(m):
    """check_feature_drift flags a spread change with an equal mean, a small-unit shift, and nothing else"""
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(3000, 3)) * np.array([1.0, 0.01, 1000.0])
    cur = rng.normal(size=(3000, 3)) * np.array([3.0, 0.01, 1000.0]) + np.array([0.0, 0.01, 0.0])
    got = np.asarray(m.check_feature_drift(ref, cur)).tolist()
    assert got == [True, True, False], f"expected [True, True, False], got {got}"
