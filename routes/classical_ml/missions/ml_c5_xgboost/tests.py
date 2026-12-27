import math
import numpy as np
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy, binary_log_loss


def test_leaf_weight_minimizes_quadratic(m):
    """xgb_leaf_weight minimizes G*w + 0.5*(H + lambda)*w^2"""
    G, H, lam = -3.0, 2.0, 0.5
    w = m.xgb_leaf_weight(G, H, lam)
    assert abs(w - 1.2) < 1e-12, f"expected -G/(H+lam) = 1.2, got {w}"
    obj = lambda v: G * v + 0.5 * (H + lam) * v * v
    assert obj(w) < obj(w + 0.01) and obj(w) < obj(w - 0.01)
    assert abs(m.xgb_leaf_weight(-3.0, 2.0, 100.0)) < 0.03, "large lambda must shrink the leaf toward 0"


def test_split_gain_equals_objective_drop(m):
    """xgb_split_gain equals the drop in the optimal second-order objective, minus gamma"""
    GL, HL, GR, HR, lam = -4.0, 3.0, 2.5, 2.0, 1.0
    best = lambda G, H: -0.5 * G * G / (H + lam)
    want = best(GL + GR, HL + HR) - best(GL, HL) - best(GR, HR)
    assert abs(m.xgb_split_gain(GL, HL, GR, HR, lam, 0.0) - want) < 1e-12
    assert abs(m.xgb_split_gain(GL, HL, GR, HR, lam, 0.7) - (want - 0.7)) < 1e-12, "gamma is subtracted once per split"
    vec = m.xgb_split_gain(np.array([GL, 0.0]), np.array([HL, 1.0]), np.array([GR, 0.0]), np.array([HR, 1.0]), lam, 0.0)
    assert vec.shape == (2,) and abs(vec[1]) < 1e-12


def test_hist_split_matches_brute_force(m):
    """best_xgb_split_hist agrees with a brute-force scan over every (feature, bin)"""
    rng = np.random.default_rng(0)
    Xb = rng.integers(0, 8, size=(200, 4))
    g = rng.normal(0.0, 1.0, size=200) + 0.8 * (Xb[:, 2] > 4)
    h = rng.uniform(0.05, 0.25, size=200)
    best = (None, None, 0.0)
    for j in range(4):
        for b in range(7):
            L = Xb[:, j] <= b
            if h[L].sum() < 2.0 or h[~L].sum() < 2.0:
                continue
            v = m.xgb_split_gain(g[L].sum(), h[L].sum(), g[~L].sum(), h[~L].sum(), 1.0, 0.1)
            if v > best[2]:
                best = (j, b, v)
    j, b, gain = m.best_xgb_split_hist(Xb, g, h, reg_lambda=1.0, gamma=0.1, min_child_weight=2.0)
    assert (j, b) == best[:2], f"expected split {best[:2]}, got {(j, b)}"
    assert abs(gain - best[2]) < 1e-9


def test_gamma_and_child_weight_block_splits(m):
    """best_xgb_split_hist returns (None, None, 0.0) when gamma or min_child_weight forbids every split"""
    Xb = np.array([[0], [0], [1], [1]])
    g = np.array([0.5, 0.5, -0.5, -0.5])
    h = np.full(4, 0.25)
    j, b, gain = m.best_xgb_split_hist(Xb, g, h, reg_lambda=1.0, gamma=0.0, min_child_weight=0.1)
    assert (j, b) == (0, 0) and abs(gain - 2.0 / 3.0) < 1e-12, f"expected gain 2/3, got {gain}"
    assert m.best_xgb_split_hist(Xb, g, h, reg_lambda=1.0, gamma=1.0, min_child_weight=0.1) == (None, None, 0.0)
    assert m.best_xgb_split_hist(Xb, g, h, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0) == (None, None, 0.0)


def test_booster_first_tree_and_accuracy(m):
    """XGBoostBinary starts at the log-odds, takes exact Newton leaves, and classifies two moons"""
    X = np.array([[0.0], [0.0], [0.0], [0.0], [1.0], [1.0], [1.0], [1.0]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    one = m.XGBoostBinary(n_estimators=1, lr=1.0, max_depth=1, reg_lambda=1.0, n_bins=4, min_child_weight=0.5).fit(X, y)
    F = one.decision_function(X)
    assert np.allclose(F, [-1.0] * 4 + [1.0] * 4), f"leaf should be -G/(H+1) = 2/(1+1) = 1, got {F}"
    skew = m.XGBoostBinary(n_estimators=0).fit(X, np.array([0, 0, 0, 0, 0, 0, 1, 1]))
    assert abs(skew.init_ - math.log(0.25 / 0.75)) < 1e-9

    X_tr, y_tr = make_two_moons(n=300, noise=0.2, seed=3)
    X_te, y_te = make_two_moons(n=300, noise=0.2, seed=5)
    clf = m.XGBoostBinary(n_estimators=50, lr=0.2, max_depth=3).fit(X_tr, y_tr)
    p = clf.predict_proba(X_te)
    assert p.shape == (300,) and np.all((p > 0) & (p < 1))
    assert accuracy(y_te, clf.predict(X_te)) > 0.92
    assert binary_log_loss(y_te, p) < 0.25
