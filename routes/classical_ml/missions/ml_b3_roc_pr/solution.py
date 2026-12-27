import math
import numpy as np


def roc_curve_and_auc(y_true, scores):
    """Tie-aware ROC curve and exact trapezoidal ROC-AUC.

    y_true: 1-D binary labels {0, 1}.
    scores: 1-D real-valued scores (higher means more likely positive).

    Returns (fpr, tpr, thresholds, auc) where fpr, tpr, thresholds are 1-D float64
    arrays starting at (0.0, 0.0, inf) and ending at (1.0, 1.0, min_score).
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    order = np.argsort(-s, kind="mergesort")
    y_s = y[order]
    s_s = s[order]
    tps = np.cumsum(y_s)
    fps = np.cumsum(1 - y_s)
    distinct = np.r_[np.where(np.diff(s_s) != 0)[0], len(s_s) - 1]
    tp = tps[distinct]
    fp = fps[distinct]
    thresholds = np.r_[np.inf, s_s[distinct]]
    tpr = np.r_[0.0, tp / max(n_pos, 1)]
    fpr = np.r_[0.0, fp / max(n_neg, 1)]
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * 0.5 * (tpr[1:] + tpr[:-1])))
    return fpr, tpr, thresholds, auc


def pr_curve_and_auc(y_true, scores):
    """Tie-aware Precision-Recall curve and step-wise Average Precision (AP).

    Returns (recall, precision, thresholds, ap) starting at (0.0, 1.0, inf).
    AP = sum((recall_k - recall_{k-1}) * precision_k) across distinct score thresholds.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return np.array([0.0]), np.array([1.0]), np.array([np.inf]), 0.0
    order = np.argsort(-s, kind="mergesort")
    y_s = y[order]
    s_s = s[order]
    tps = np.cumsum(y_s)
    fps = np.cumsum(1 - y_s)
    distinct = np.r_[np.where(np.diff(s_s) != 0)[0], len(s_s) - 1]
    tp = tps[distinct]
    fp = fps[distinct]
    prec_pts = tp / np.maximum(tp + fp, 1)
    rec_pts = tp / n_pos
    rec_prev = np.r_[0.0, rec_pts[:-1]]
    ap = float(np.sum((rec_pts - rec_prev) * prec_pts))
    recall = np.r_[0.0, rec_pts]
    precision = np.r_[1.0, prec_pts]
    thresholds = np.r_[np.inf, s_s[distinct]]
    return recall, precision, thresholds, ap


def mcc_score(y_true, y_pred):
    """Matthews Correlation Coefficient in [-1, 1]. Returns 0.0 if denominator is 0."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tp = float(np.sum((yt == 1) & (yp == 1)))
    tn = float(np.sum((yt == 0) & (yp == 0)))
    fp = float(np.sum((yt == 0) & (yp == 1)))
    fn = float(np.sum((yt == 1) & (yp == 0)))
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0.0:
        return 0.0
    return float((tp * tn - fp * fn) / denom)


def bayes_optimal_threshold(cost_fp, cost_fn):
    """Expected-cost-minimizing probability threshold for binary decisions.

    Predict positive when calibrated P(y=1 | x) >= cost_fp / (cost_fp + cost_fn).
    """
    return float(cost_fp / (cost_fp + cost_fn))
