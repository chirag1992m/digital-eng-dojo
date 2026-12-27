import math
import numpy as np
from cml_lab.utils import pr_auc_exact, roc_auc_exact


def test_roc_curve_extremes(m):
    """roc_curve_and_auc gives 1.0 for perfect, 0.0 for reversed, and 0.5 for constant scores"""
    y = np.array([0, 0, 0, 1, 1, 1])
    fpr, tpr, thr, auc = m.roc_curve_and_auc(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]))
    assert abs(auc - 1.0) < 1e-12
    assert fpr[0] == 0.0 and tpr[0] == 0.0 and fpr[-1] == 1.0 and tpr[-1] == 1.0
    assert len(fpr) == len(tpr) == len(thr)

    _, _, _, auc_rev = m.roc_curve_and_auc(y, np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]))
    assert abs(auc_rev - 0.0) < 1e-12

    _, _, _, auc_tie = m.roc_curve_and_auc(y, np.full(6, 0.5))
    assert abs(auc_tie - 0.5) < 1e-12, f"all-tied scores must give exact 0.5 AUC, got {auc_tie}"


def test_roc_matches_mann_whitney_with_ties(m):
    """roc_curve_and_auc matches exact tie-aware Mann-Whitney U AUC"""
    rng = np.random.default_rng(14)
    y = rng.integers(0, 2, size=120)
    scores = np.round(rng.normal(0.0, 1.0, size=120) + 1.1 * y, 1)  # deliberate ties
    fpr, tpr, thr, auc = m.roc_curve_and_auc(y, scores)
    want = roc_auc_exact(y, scores)
    assert np.all(np.diff(fpr) >= -1e-12) and np.all(np.diff(tpr) >= -1e-12)
    assert abs(auc - want) < 1e-10, f"expected {want:.8f}, got {auc:.8f}"


def test_pr_curve_matches_exact_ap(m):
    """pr_curve_and_auc matches exact step-wise Average Precision on rare-positive data"""
    rng = np.random.default_rng(29)
    y = np.zeros(500, dtype=np.int64)
    y[:10] = 1
    scores = np.round(rng.normal(0.0, 1.0, size=500) + 2.2 * y, 2)
    rec, prec, thr, ap = m.pr_curve_and_auc(y, scores)
    want = pr_auc_exact(y, scores)
    assert len(rec) == len(prec) == len(thr)
    assert rec[0] == 0.0 and prec[0] == 1.0 and abs(rec[-1] - 1.0) < 1e-12
    assert np.all(np.diff(rec) >= -1e-12)
    assert abs(ap - want) < 1e-10, f"expected AP {want:.8f}, got {ap:.8f}"


def test_mcc_score_cases(m):
    """mcc_score handles perfect, inverted, all-zero, and asymmetric confusion matrices"""
    y = np.array([1] * 10 + [0] * 990)
    assert abs(m.mcc_score(y, y) - 1.0) < 1e-12
    assert abs(m.mcc_score(y, 1 - y) - (-1.0)) < 1e-12
    assert m.mcc_score(y, np.zeros_like(y)) == 0.0, "all-zero predictor must have MCC = 0.0"

    # Manual check: TP=30, FP=10, FN=20, TN=40
    yt = np.array([1] * 50 + [0] * 50)
    yp = np.array([1] * 30 + [0] * 20 + [1] * 10 + [0] * 40)
    want = (30 * 40 - 10 * 20) / math.sqrt(40 * 50 * 50 * 60)
    assert abs(m.mcc_score(yt, yp) - want) < 1e-10


def test_bayes_optimal_threshold(m):
    """bayes_optimal_threshold returns cost_fp / (cost_fp + cost_fn)"""
    assert abs(m.bayes_optimal_threshold(1.0, 1.0) - 0.5) < 1e-12
    assert abs(m.bayes_optimal_threshold(1.0, 20.0) - (1.0 / 21.0)) < 1e-12
    assert abs(m.bayes_optimal_threshold(5.0, 15.0) - 0.25) < 1e-12
