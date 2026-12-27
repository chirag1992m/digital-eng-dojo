import math
import numpy as np


def roc_curve_and_auc(y_true, scores):
    """Tie-aware ROC curve and exact trapezoidal ROC-AUC.

    y_true: 1-D binary labels {0, 1}.
    scores: 1-D real-valued scores (higher means more likely positive).

    Returns (fpr, tpr, thresholds, auc) where fpr, tpr, thresholds are 1-D float64
    arrays starting at (0.0, 0.0, inf) and ending at (1.0, 1.0, min_score).
    """
    # TODO 1: sort descending by scores, group tied scores, build (fpr, tpr, thresholds), integrate AUC
    raise NotImplementedError


def pr_curve_and_auc(y_true, scores):
    """Tie-aware Precision-Recall curve and step-wise Average Precision (AP).

    Returns (recall, precision, thresholds, ap) starting at (0.0, 1.0, inf).
    AP = sum((recall_k - recall_{k-1}) * precision_k) across distinct score thresholds.
    """
    # TODO 2: sort descending by scores, group ties, compute precision/recall and step-wise AP
    raise NotImplementedError


def mcc_score(y_true, y_pred):
    """Matthews Correlation Coefficient in [-1, 1]. Returns 0.0 if denominator is 0."""
    # TODO 3: count TP, TN, FP, FN as float64 and return (TP*TN - FP*FN) / sqrt(...)
    raise NotImplementedError


def bayes_optimal_threshold(cost_fp, cost_fn):
    """Expected-cost-minimizing probability threshold for binary decisions.

    Predict positive when calibrated P(y=1 | x) >= cost_fp / (cost_fp + cost_fn).
    """
    # TODO 4: return float(cost_fp / (cost_fp + cost_fn))
    raise NotImplementedError
