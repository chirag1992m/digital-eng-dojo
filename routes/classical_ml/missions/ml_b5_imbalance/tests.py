import math
import numpy as np
from cml_lab.utils import sigmoid


def test_weighted_logistic_prior_intercept(m):
    """weighted_logistic_fit shifts the intercept to match the effective weighted prior"""
    X = np.zeros((200, 3), dtype=np.float64)
    y = np.array([1] * 20 + [0] * 180, dtype=np.int64)
    w, b = m.weighted_logistic_fit(X, y, pos_weight=9.0, l2=1e-2, lr=0.2, steps=100)
    assert np.allclose(w, 0.0, atol=1e-8)
    assert abs(sigmoid(b) - 0.5) < 0.02, f"with 20 pos * 9 vs 180 neg, expected sigmoid(b) ~= 0.5, got {sigmoid(b):.4f}"


def test_weighted_logistic_separates_and_boosts_recall(m):
    """higher pos_weight increases positive probabilities and recall on imbalanced data"""
    rng = np.random.default_rng(15)
    n_neg, n_pos = 380, 20
    X = np.vstack([rng.normal(0.0, 1.0, size=(n_neg, 3)), rng.normal([1.6, -1.2, 0.8], 1.0, size=(n_pos, 3))])
    y = np.array([0] * n_neg + [1] * n_pos, dtype=np.int64)

    w1, b1 = m.weighted_logistic_fit(X, y, pos_weight=1.0, l2=1e-2, lr=0.4, steps=500)
    w2, b2 = m.weighted_logistic_fit(X, y, pos_weight=19.0, l2=1e-2, lr=0.4, steps=500)
    p1 = sigmoid(X @ w1 + b1)
    p2 = sigmoid(X @ w2 + b2)
    assert float(np.mean(p2)) > 2.5 * float(np.mean(p1)), "pos_weight=19 must substantially raise predicted probabilities"
    rec1 = float(np.mean(p1[y == 1] >= 0.5))
    rec2 = float(np.mean(p2[y == 1] >= 0.5))
    assert rec2 > rec1, f"expected higher recall with pos_weight=19 ({rec2:.2f} vs {rec1:.2f})"


def test_smote_oversample_ratio_and_convex_hull(m):
    """smote_oversample hits target_ratio via convex interpolation among minority neighbors"""
    rng = np.random.default_rng(21)
    X_neg = rng.uniform(0.0, 2.0, size=(180, 3))
    X_pos = rng.uniform(10.0, 12.0, size=(20, 3))
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * 180 + [1] * 20, dtype=np.int64)

    Xr, yr = m.smote_oversample(X, y, k=5, target_ratio=0.5, seed=7)
    assert len(Xr) == 360 and len(yr) == 360
    assert int(np.sum(yr == 1)) == 180 and int(np.sum(yr == 0)) == 180
    # Synthetic points are appended after original samples and must lie inside minority bounding box
    X_synth = Xr[len(X):]
    assert np.all(X_synth >= 10.0 - 1e-12) and np.all(X_synth <= 12.0 + 1e-12)
    # Not just exact duplicates of minority rows
    min_dists = np.min(np.linalg.norm(X_synth[:, None, :] - X_pos[None, :, :], axis=2), axis=1)
    assert float(np.mean(min_dists > 1e-4)) > 0.9, "SMOTE should interpolate new points, not duplicate rows"

    Xr2, yr2 = m.smote_oversample(X, y, k=5, target_ratio=0.5, seed=7)
    assert np.allclose(Xr, Xr2) and np.array_equal(yr, yr2)


def test_recalibrate_prior_shift_exact_bayes(m):
    """recalibrate_prior_shift is exact Bayes inversion, round-trips cleanly, and stays finite"""
    p = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    assert np.allclose(m.recalibrate_prior_shift(p, 0.2, 0.2), p, atol=1e-12)
    assert abs(m.recalibrate_prior_shift(0.5, 0.5, 0.02) - 0.02) < 1e-12

    shifted = m.recalibrate_prior_shift(p, 0.5, 0.02)
    back = m.recalibrate_prior_shift(shifted, 0.02, 0.5)
    assert np.allclose(back, p, atol=1e-10)
    assert np.all(np.diff(shifted) > 0.0), "prior shift must strictly preserve rank order"

    ext = m.recalibrate_prior_shift(np.array([0.0, 1.0]), 0.5, 0.02)
    assert np.all(np.isfinite(ext)) and ext[0] >= 0.0 and ext[1] <= 1.0
