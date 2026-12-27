import numpy as np
from cml_lab.datasets import make_friedman1
from cml_lab.utils import r2_score, rmse


def test_regression_tree_step_and_constant(m):
    """DecisionTreeRegressor recovers clean step functions and handles constant targets"""
    X = np.linspace(0.0, 10.0, 40)[:, None]
    y = np.where(X[:, 0] < 5.0, -3.0, 7.0)
    tree = m.DecisionTreeRegressor(max_depth=2, min_samples_leaf=2).fit(X, y)
    assert rmse(y, tree.predict(X)) < 1e-10

    const_tree = m.DecisionTreeRegressor(max_depth=4).fit(X, np.full(40, 4.2))
    assert np.allclose(const_tree.predict(X), 4.2, atol=1e-10)


def test_regression_tree_feature_subsampling(m):
    """DecisionTreeRegressor with max_features=1 produces different trees across seeds"""
    X, y = make_friedman1(n=180, d=10, noise=0.5, seed=2)
    t1 = m.DecisionTreeRegressor(max_depth=5, max_features=1, seed=1).fit(X, y)
    t2 = m.DecisionTreeRegressor(max_depth=5, max_features=1, seed=2).fit(X, y)
    diff = float(np.mean(np.abs(t1.predict(X) - t2.predict(X))))
    assert diff > 0.25, f"max_features=1 trees with different seeds should differ, got mean diff={diff:.4f}"


def test_random_forest_oob_not_in_bag(m):
    """RandomForestRegressor computes true OOB predictions (~36.8% OOB) without in-bag leakage"""
    X_tr, y_tr = make_friedman1(n=260, d=10, noise=1.5, seed=4)
    X_te, y_te = make_friedman1(n=200, d=10, noise=1.5, seed=9)
    rf = m.RandomForestRegressor(n_estimators=40, max_depth=8, max_features="sqrt", seed=4).fit(X_tr, y_tr)

    assert len(rf.trees_) == 40
    assert rf.oob_prediction_ is not None and rf.oob_prediction_.shape == (260,)
    assert np.all(np.isfinite(rf.oob_prediction_)), "at B=40 every row should have OOB predictions"
    if getattr(rf, "oob_masks_", None):
        mean_oob_frac = float(np.mean([np.mean(mask) for mask in rf.oob_masks_]))
        assert 0.30 <= mean_oob_frac <= 0.44, f"expected ~36.8% OOB per tree, got {100 * mean_oob_frac:.1f}%"

    train_r2 = r2_score(y_tr, rf.predict(X_tr))
    test_r2 = r2_score(y_te, rf.predict(X_te))
    oob_r2 = float(rf.oob_score_)
    assert abs(oob_r2 - test_r2) < 0.18, f"OOB R2 ({oob_r2:.3f}) should track test R2 ({test_r2:.3f})"
    assert oob_r2 < train_r2 - 0.08, (
        f"OOB R2 ({oob_r2:.3f}) is suspiciously close to train R2 ({train_r2:.3f}) — "
        "make sure OOB predictions ONLY average trees where row i was excluded!"
    )


def test_random_forest_beats_single_tree(m):
    """RandomForestRegressor substantially cuts test RMSE below a single tree on Friedman1"""
    X_tr, y_tr = make_friedman1(n=260, d=10, noise=1.5, seed=7)
    X_te, y_te = make_friedman1(n=200, d=10, noise=1.5, seed=42)
    single = m.DecisionTreeRegressor(max_depth=8, min_samples_leaf=2, seed=7).fit(X_tr, y_tr)
    rf = m.RandomForestRegressor(n_estimators=40, max_depth=8, max_features=4, seed=7).fit(X_tr, y_tr)
    r_single = rmse(y_te, single.predict(X_te))
    r_rf = rmse(y_te, rf.predict(X_te))
    assert r_rf < 0.85 * r_single, f"RF RMSE ({r_rf:.3f}) should cut single tree ({r_single:.3f}) by >15%"


def test_feature_subsampling_lowers_correlation(m):
    """Feature subsampling lowers pairwise tree prediction correlation vs full-feature Bagging"""
    X_tr, y_tr = make_friedman1(n=240, d=10, noise=1.5, seed=11)
    X_te, _ = make_friedman1(n=180, d=10, noise=1.5, seed=19)
    bag = m.RandomForestRegressor(n_estimators=30, max_depth=8, max_features=10, seed=11).fit(X_tr, y_tr)
    rf = m.RandomForestRegressor(n_estimators=30, max_depth=8, max_features=3, seed=11).fit(X_tr, y_tr)

    def _mean_pred_corr(forest):
        P = np.array([t.predict(X_te) for t in forest.trees_])
        C = np.corrcoef(P)
        b = len(forest.trees_)
        return float((np.sum(C) - b) / (b * (b - 1)))

    rho_bag = _mean_pred_corr(bag)
    rho_rf = _mean_pred_corr(rf)
    assert rho_rf < rho_bag - 0.05, f"expected RF rho ({rho_rf:.3f}) < Bagging rho ({rho_bag:.3f})"
