import math
import numpy as np
from cml_lab.datasets import make_friedman1, make_two_moons
from cml_lab.utils import accuracy, binary_log_loss, rmse, sigmoid


def test_gbdt_squared_friedman(m):
    """GradientBoostingRegressor with squared loss fits nonlinear Friedman1 cleanly"""
    X_tr, y_tr = make_friedman1(n=220, d=6, noise=1.0, seed=3)
    X_te, y_te = make_friedman1(n=180, d=6, noise=1.0, seed=9)
    reg = m.GradientBoostingRegressor(n_estimators=70, learning_rate=0.15, max_depth=3, loss="squared").fit(X_tr, y_tr)
    r = rmse(y_te, reg.predict(X_te))
    assert r < 2.35, f"expected squared GBDT test RMSE < 2.35 on clean Friedman1, got {r:.3f}"


def test_gbdt_huber_resists_outliers(m):
    """Huber-loss GBDT stays accurate under 6% severe target outliers while squared loss degrades"""
    X_tr, y_tr = make_friedman1(n=220, d=6, noise=1.0, seed=5)
    X_te, y_te = make_friedman1(n=180, d=6, noise=1.0, seed=11)
    y_corrupt = y_tr.copy()
    rng = np.random.default_rng(5)
    out_idx = rng.choice(len(y_tr), size=14, replace=False)
    y_corrupt[out_idx] += np.where(np.arange(14) % 2 == 0, 38.0, -38.0)

    sq = m.GradientBoostingRegressor(n_estimators=60, learning_rate=0.15, max_depth=3, loss="squared").fit(X_tr, y_corrupt)
    hb = m.GradientBoostingRegressor(n_estimators=60, learning_rate=0.15, max_depth=3, loss="huber", huber_delta=1.5).fit(X_tr, y_corrupt)
    r_sq = rmse(y_te, sq.predict(X_te))
    r_hb = rmse(y_te, hb.predict(X_te))
    assert r_hb < 0.65 * r_sq, f"Huber RMSE ({r_hb:.2f}) should beat Squared ({r_sq:.2f}) by >35% under severe outliers"
    assert r_hb < 2.8, f"Huber RMSE should stay clean (<2.8), got {r_hb:.2f}"


def test_gbdt_depth_interactions_and_subsample(m):
    """Depth-3 trees capture x0 * x1 interactions that depth-1 stumps miss, and subsample works"""
    rng = np.random.default_rng(17)
    X_tr = rng.uniform(-1.0, 1.0, size=(200, 3))
    X_te = rng.uniform(-1.0, 1.0, size=(200, 3))
    y_tr = 5.0 * X_tr[:, 0] * X_tr[:, 1] + rng.normal(0.0, 0.25, size=200)
    y_te = 5.0 * X_te[:, 0] * X_te[:, 1]

    d1 = m.GradientBoostingRegressor(n_estimators=50, learning_rate=0.15, max_depth=1, subsample=0.8, seed=1).fit(X_tr, y_tr)
    d3 = m.GradientBoostingRegressor(n_estimators=50, learning_rate=0.15, max_depth=3, subsample=0.8, seed=1).fit(X_tr, y_tr)
    r1 = rmse(y_te, d1.predict(X_te))
    r3 = rmse(y_te, d3.predict(X_te))
    assert r3 < 0.60 * r1, f"depth-3 ({r3:.3f}) should crush depth-1 stumps ({r1:.3f}) on pure interaction y = 5*x0*x1"


def test_gbdt_binary_log_odds_newton_and_moons(m):
    """GradientBoostingBinaryClassifier initializes at log-odds, uses Newton leaf updates, and fits two-moons"""
    X_tiny = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    y_tiny = np.array([0, 0, 0, 0, 1])
    clf0 = m.GradientBoostingBinaryClassifier(n_estimators=0).fit(X_tiny, y_tiny)
    want_init = math.log(0.2 / 0.8)
    assert abs(clf0.init_ - want_init) < 1e-9, f"expected F_0 = {want_init:.4f}, got {clf0.init_:.4f}"

    # Verify exact Newton leaf value sum(y - p) / sum(p * (1 - p)) on a depth-0 stump
    X_step = np.array([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0]])
    y_step = np.array([0, 0, 0, 1, 1, 1])
    clf1 = m.GradientBoostingBinaryClassifier(n_estimators=1, learning_rate=1.0, max_depth=1).fit(X_step, y_step)
    # At F_0 = 0 -> p = 0.5, left leaf has r = -0.5, w = 0.25 -> Newton step = -0.5 / 0.25 = -2.0
    F_out = clf1.decision_function(X_step)
    assert abs(F_out[0] - (-2.0)) < 1e-6 and abs(F_out[-1] - 2.0) < 1e-6, (
        f"Newton leaf step should give logits [-2, +2], got {F_out}"
    )

    X_tr, y_tr = make_two_moons(n=220, noise=0.18, seed=7)
    X_te, y_te = make_two_moons(n=220, noise=0.18, seed=19)
    clf = m.GradientBoostingBinaryClassifier(n_estimators=60, learning_rate=0.15, max_depth=3).fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    assert probs.shape == (220,) and np.all((probs > 0.0) & (probs < 1.0))
    assert accuracy(y_te, clf.predict(X_te)) > 0.88
    assert binary_log_loss(y_te, probs) < 0.35
