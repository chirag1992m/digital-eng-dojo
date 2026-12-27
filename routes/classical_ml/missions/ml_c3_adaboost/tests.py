import math
import time
import numpy as np
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy


def test_weighted_stump_exact_and_reweighting(m):
    """weighted_stump_fit finds exact polarity/threshold and responds to sample weights"""
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([-1, -1, 1, 1])
    w = np.array([0.25, 0.25, 0.25, 0.25])
    f, th, pol, err = m.weighted_stump_fit(X, y, w)
    assert f == 0 and abs(th - 2.5) < 1e-10 and pol == 1 and abs(err) < 1e-10

    # Reversed polarity
    f2, th2, pol2, err2 = m.weighted_stump_fit(X, -y, w)
    assert f2 == 0 and abs(th2 - 2.5) < 1e-10 and pol2 == -1 and abs(err2) < 1e-10

    # Non-separable 1-D case where sample weights decide which region to classify cleanly
    y_hard = np.array([-1, 1, -1, 1])
    w_heavy_left = np.array([0.45, 0.45, 0.05, 0.05])
    _, th_h, _, err_h = m.weighted_stump_fit(X, y_hard, w_heavy_left)
    assert abs(th_h - 1.5) < 1e-10 and abs(err_h - 0.05) < 1e-10, (
        f"expected weighted cut at 1.5 (err 0.05), got th={th_h}, err={err_h}"
    )


def test_weighted_stump_ties_and_speed(m):
    """weighted_stump_fit handles ties cleanly and scales in O(d n log n)"""
    X_tie = np.array([[1.0], [1.0], [2.0]])
    y_tie = np.array([-1, 1, 1])
    w_tie = np.array([0.4, 0.3, 0.3])
    _, th, pol, err = m.weighted_stump_fit(X_tie, y_tie, w_tie)
    assert abs(th - 1.5) < 1e-10 and pol == 1 and abs(err - 0.3) < 1e-10

    rng = np.random.default_rng(7)
    Xb = rng.normal(0.0, 1.0, size=(1500, 4))
    yb = np.where(Xb[:, 1] > -0.2, 1, -1)
    wb = np.full(1500, 1.0 / 1500.0)
    t0 = time.perf_counter()
    fb, thb, polb, errb = m.weighted_stump_fit(Xb, yb, wb)
    dt = time.perf_counter() - t0
    assert fb == 1 and abs(thb - (-0.2)) < 0.03 and polb == 1 and errb < 1e-10
    assert dt < 0.5, f"stump search took {dt:.2f}s on n=1500 — use sorted prefix weights!"


def test_adaboost_alpha_and_weight_update(m):
    """AdaBoostClassifier computes exact alpha_m and upweights misclassified points"""
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    y = np.array([-1, -1, 1, -1, 1])
    clf = m.AdaBoostClassifier(n_estimators=1).fit(X, y)
    assert len(clf.alphas_) == 1
    eps = clf.errors_[0]
    want_alpha = 0.5 * math.log((1.0 - eps) / eps)
    assert abs(clf.alphas_[0] - want_alpha) < 1e-10
    w = clf.final_weights_
    assert abs(float(np.sum(w)) - 1.0) < 1e-10
    pred = m.stump_predict(X, *clf.stumps_[0])
    wrong = pred != y
    assert np.all(w[wrong] > np.max(w[~wrong])), "misclassified rows must receive strictly higher weight"


def test_adaboost_nonlinear_moons_and_margins(m):
    """AdaBoost separates nonlinear two-moons and boosts margins over rounds"""
    X_tr, y0 = make_two_moons(n=220, noise=0.06, seed=3)
    X_te, yt0 = make_two_moons(n=220, noise=0.06, seed=9)
    y_tr = np.where(y0 == 1, 1, -1)
    y_te = np.where(yt0 == 1, 1, -1)

    clf10 = m.AdaBoostClassifier(n_estimators=10).fit(X_tr, y_tr)
    clf80 = m.AdaBoostClassifier(n_estimators=80).fit(X_tr, y_tr)

    assert accuracy(y_te, clf80.predict(X_te)) > 0.94
    m10 = clf10.margins(X_tr, y_tr)
    m80 = clf80.margins(X_tr, y_tr)
    assert np.all((m80 >= -1.0 - 1e-9) & (m80 <= 1.0 + 1e-9))
    assert float(np.quantile(m80, 0.10)) > float(np.quantile(m10, 0.10)), (
        "10th-percentile training margin should increase from round 10 to round 80"
    )


def test_adaboost_label_noise_weight_spike(m):
    """Under label noise, exponential loss concentrates sample weight on flipped labels"""
    X, y0 = make_two_moons(n=200, noise=0.06, seed=11)
    y = np.where(y0 == 1, 1, -1)
    rng = np.random.default_rng(11)
    flip_idx = rng.choice(len(y), size=24, replace=False)
    flipped = np.zeros(len(y), dtype=bool)
    flipped[flip_idx] = True
    y_noisy = np.where(flipped, -y, y)

    clf = m.AdaBoostClassifier(n_estimators=60).fit(X, y_noisy)
    ratio = float(np.mean(clf.final_weights_[flipped]) / np.mean(clf.final_weights_[~flipped]))
    assert ratio > 2.0, f"expected flipped labels to carry >2x mean weight, got {ratio:.2f}x"
