import numpy as np
from cml_lab.datasets import make_friedman1
from cml_lab.utils import rmse


def _id_trap(n, rng):
    """Three binary signals plus one continuous random ID in the last column."""
    B = rng.integers(0, 2, size=(n, 3)).astype(np.float64)
    X = np.column_stack([B, rng.uniform(0.0, 1.0, size=n)])
    return X, B @ np.array([1.2, 0.9, 0.6]) + rng.normal(0.0, 1.5, size=n)


def test_importance_ignores_random_id(m):
    """rank_feature_importances gives a random high-cardinality ID no credit on held-out data"""
    rng = np.random.default_rng(0)
    X, y = _id_trap(400, rng)
    X_val, y_val = _id_trap(400, rng)
    forest = m.fit_random_forest(X, y, n_trees=20, seed=0)
    imp = m.rank_feature_importances(forest, X_val, y_val, seed=0)
    assert imp.shape == (4,)
    assert int(np.argmax(imp)) == 0, f"x0 is the strongest signal, but feature {int(np.argmax(imp))} ranked #1: {np.round(imp, 3)}"
    assert imp[3] < 0.35 * imp[0], f"the random ID got {imp[3]:.3f} vs {imp[0]:.3f} for x0"


def test_gbdt_fits_residuals(m):
    """fit_gbdt_regressor converges to the target instead of re-adding it every round"""
    X, y = make_friedman1(n=300, d=5, noise=0.5, seed=1)
    X_te, y_te = make_friedman1(n=300, d=5, noise=0.5, seed=2)
    model = m.fit_gbdt_regressor(X, y, n_trees=40, lr=0.15)
    r = rmse(y_te, model.predict(X_te))
    assert abs(float(np.mean(model.predict(X))) - float(np.mean(y))) < 0.5, "mean prediction drifted away from mean(y)"
    assert r < 0.55 * float(np.std(y_te)), f"test RMSE {r:.1f} vs target std {np.std(y_te):.1f}"


def test_forest_trees_are_diverse(m):
    """fit_random_forest grows different trees and beats a single one"""
    X, y = make_friedman1(n=250, d=6, noise=1.5, seed=3)
    X_te, y_te = make_friedman1(n=300, d=6, noise=1.5, seed=4)
    forest = m.fit_random_forest(X, y, n_trees=20, seed=0)
    P = np.array([t.predict(X_te) for t in forest.trees])
    spread = float(np.mean(np.std(P, axis=0)))
    assert spread > 0.5, f"trees disagree by only {spread:.3f}: they are copies of each other"
    single = float(np.mean([rmse(y_te, p) for p in P]))
    assert rmse(y_te, forest.predict(X_te)) < 0.85 * single, "averaging should clearly beat the average single tree"


def test_constant_target_is_stable(m):
    """forest and boosting both return the constant on a constant target"""
    X = np.random.default_rng(5).normal(size=(40, 3))
    y = np.zeros(40)
    assert np.allclose(m.fit_random_forest(X, y, n_trees=3).predict(X), 0.0)
    assert np.allclose(m.fit_gbdt_regressor(X, y, n_trees=3).predict(X), 0.0)
